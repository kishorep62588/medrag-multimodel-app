"""FastAPI backend for multimodal medical-image RAG.

Run:  uvicorn app.main:app --reload --port 8000      (docs at http://localhost:8000/docs)
"""
import json
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from . import analyze as A
from .config import ALLOWED_IMAGE_TYPES, DIAGNOSES, SEQUENCES, settings
from .db import Analysis, Case, SessionLocal, get_db, init_db
from .embeddings import MissingKeyError
from .imaging import ImageError, load_image, save_png
from .retrieval import get_library

init_db()
app = FastAPI(title="Multimodal Medical RAG", version="1.0",
              description="Retrieve similar cases (images + reports) and write a cited comparison. Decision support only.")
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"])
app.mount("/files", StaticFiles(directory=settings.data_dir), name="files")


def library():
    try:
        return get_library()
    except MissingKeyError as e:
        raise HTTPException(503, str(e))


async def read_upload(f: UploadFile) -> tuple[bytes, str]:
    ext = Path(f.filename or "").suffix.lower()
    if ext not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(415, f"Unsupported file type {ext or '?'}; use {', '.join(sorted(ALLOWED_IMAGE_TYPES))}")
    data = await f.read()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File larger than {settings.max_upload_mb} MB")
    return data, f.filename


@app.get("/api/health")
def health(db: Session = Depends(get_db)):
    info = {"cases": db.scalar(select(func.count(Case.id))) or 0, "llm": {"provider": settings.llm_provider, "model": A.llm_name()},
            "image_embeddings": settings.image_embedding_provider, "text_embeddings": settings.text_embedding_provider}
    try:
        lib = get_library()
        info.update({"image_vectors": lib.images.count, "report_vectors": lib.reports.count, "needs_reindex": lib.needs_reindex,
                     "image_model": lib.img_emb.id, "text_model": lib.txt_emb.id, "text_to_image": lib.img_emb.cross_modal})
    except Exception as e:                                  # missing key / model: report instead of crashing
        info.update({"error": str(e), "image_vectors": 0, "report_vectors": 0, "needs_reindex": False})
    return info


@app.get("/api/options")
def options():
    return {"diagnoses": DIAGNOSES, "sequences": SEQUENCES}


# ------------------------------------------------------------------ case library
@app.get("/api/cases")
def list_cases(diagnosis: str | None = None, sequence: str | None = None, db: Session = Depends(get_db)):
    q = select(Case).order_by(Case.case_id)
    if diagnosis:
        q = q.where(Case.diagnosis == diagnosis)
    if sequence:
        q = q.where(Case.sequence == sequence)
    return [c.to_dict() for c in db.scalars(q).all()]


@app.get("/api/cases/{cid}")
def get_case(cid: int, db: Session = Depends(get_db)):
    c = db.get(Case, cid)
    if not c:
        raise HTTPException(404, "Case not found")
    return c.to_dict()


@app.post("/api/cases", status_code=201)
async def add_case(image: UploadFile = File(...), case_id: str = Form(...), diagnosis: str = Form(...),
                   report: str = Form(""), sequence: str = Form("Other"), modality: str = Form("MRI"),
                   body_part: str = Form("Brain"), age: int | None = Form(None), sex: str | None = Form(None),
                   location: str | None = Form(None), size_mm: float | None = Form(None), synthetic: bool = Form(False),
                   db: Session = Depends(get_db)):
    lib = library()
    data, name = await read_upload(image)
    try:
        img = load_image(data, name)
    except ImageError as e:
        raise HTTPException(422, str(e))
    rel = f"images/{uuid.uuid4().hex}.png"
    save_png(img, settings.data_dir / rel)
    c = Case(case_id=case_id.strip(), diagnosis=diagnosis, report=report, sequence=sequence, modality=modality,
             body_part=body_part, age=age, sex=sex or None, location=location or None, size_mm=size_mm,
             image_path=rel, synthetic=synthetic)
    db.add(c)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        (settings.data_dir / rel).unlink(missing_ok=True)
        raise HTTPException(409, f"case_id {case_id} already exists")
    try:
        lib.add_cases([c])
    except Exception as e:
        db.delete(c)
        db.commit()
        (settings.data_dir / rel).unlink(missing_ok=True)
        raise HTTPException(500, f"Indexing failed: {e}")
    return c.to_dict()


@app.delete("/api/cases/{cid}")
def delete_case(cid: int, db: Session = Depends(get_db)):
    c = db.get(Case, cid)
    if not c:
        raise HTTPException(404, "Case not found")
    library().remove_cases([c.id])
    (settings.data_dir / c.image_path).unlink(missing_ok=True)
    db.delete(c)
    db.commit()
    return {"deleted": cid}


@app.post("/api/reindex")
def reindex(db: Session = Depends(get_db)):
    lib = library()
    n = lib.rebuild(db)
    return {"reindexed": n, "image_model": lib.img_emb.id, "text_model": lib.txt_emb.id}


# ------------------------------------------------------------------ search + analyse
async def _query_inputs(image: UploadFile | None, question: str | None):
    qpath = None
    if image is not None and image.filename:
        data, name = await read_upload(image)
        try:
            img = load_image(data, name)
        except ImageError as e:
            raise HTTPException(422, str(e))
        qpath = settings.queries_dir / f"{uuid.uuid4().hex}.png"
        save_png(img, qpath)
    question = (question or "").strip() or None
    if qpath is None and not question:
        raise HTTPException(422, "Provide an image, a question, or both")
    return qpath, question


def _filters(sequence, diagnosis):
    return {"sequence": sequence or None, "diagnosis": diagnosis or None}


@app.post("/api/search")
async def search(image: UploadFile | None = File(None), question: str | None = Form(None), k: int = Form(None),
                 sequence: str | None = Form(None), diagnosis: str | None = Form(None),
                 exclude_case_id: str | None = Form(None), db: Session = Depends(get_db)):
    """Retrieval only (fast, no LLM): similar cases with their images, reports and scores."""
    lib = library()
    qpath, question = await _query_inputs(image, question)
    results = lib.search(db, qpath, question, None, k or settings.top_k, _filters(sequence, diagnosis), exclude_case_id)
    return {"query_image_url": f"/files/queries/{qpath.name}" if qpath else None, "results": results}


@app.post("/api/analyze")
async def analyze(image: UploadFile | None = File(None), question: str | None = Form(None), k: int = Form(None),
                  sequence: str | None = Form(None), diagnosis: str | None = Form(None),
                  exclude_case_id: str | None = Form(None)):
    """Retrieval + written comparison, streamed as Server-Sent Events:
    query -> cases -> token ... -> done   (or error)."""
    lib = library()
    qpath, question = await _query_inputs(image, question)

    def sse(obj):
        return f"data: {json.dumps(obj)}\n\n"

    def stream():
        db = SessionLocal()
        answer, caption, cases = [], None, []
        try:
            try:
                llm = A.get_chat_model()
            except MissingKeyError as e:
                yield sse({"type": "error", "message": str(e)})
                return
            if qpath is not None:
                try:
                    caption = A.describe_image(llm, qpath)
                except Exception as e:                      # captioning is optional: keep going without it
                    yield sse({"type": "warning", "message": f"Image description skipped: {e}"})
            yield sse({"type": "query", "query_image_url": f"/files/queries/{qpath.name}" if qpath else None, "caption": caption})
            cases = lib.search(db, qpath, question, caption, k or settings.top_k, _filters(sequence, diagnosis), exclude_case_id)
            yield sse({"type": "cases", "cases": cases})
            if llm is None or not cases:
                pieces = A.extractive_answer(question, cases, caption)
            else:
                msgs = A.build_messages(question, qpath, caption, cases, with_images=settings.send_images_to_llm)
                pieces = (chunk.text for chunk in llm.stream(msgs))
            for p in pieces:
                if p:
                    answer.append(p)
                    yield sse({"type": "token", "text": p})
            rec = Analysis(question=question or "", query_image=f"queries/{qpath.name}" if qpath else None, query_caption=caption,
                           answer="".join(answer), results=[{"case_id": c["case_id"], "diagnosis": c["diagnosis"], "rrf": c["rrf"]} for c in cases],
                           llm=A.llm_name())
            db.add(rec)
            db.commit()
            yield sse({"type": "done", "analysis_id": rec.id})
        except Exception as e:
            yield sse({"type": "error", "message": f"{type(e).__name__}: {e}"})
        finally:
            db.close()

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.get("/api/history")
def history(limit: int = 20, db: Session = Depends(get_db)):
    return [a.to_dict() for a in db.scalars(select(Analysis).order_by(Analysis.id.desc()).limit(limit)).all()]
