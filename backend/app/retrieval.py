"""Multimodal retrieval: find library cases similar to a query image and/or a question.

Signals (each is a ranked list of cases), fused with Reciprocal Rank Fusion:
  image       query image  -> case images      (image embeddings, image->image)
  text→image  question     -> case images      (only for cross-modal models: gemini, medsiglip, biomedclip, clip)
  report      question     -> case reports     (text embeddings)
  keyword     question     -> case reports     (BM25, exact words such as "dural tail")
  caption     description of the query image written by the vision LLM -> case reports
"""
import re
import threading
from functools import lru_cache

from rank_bm25 import BM25Okapi
from sqlalchemy import select

from .config import settings
from .db import Case
from .embeddings import get_image_embedder, get_text_embedder
from .vectorindex import VectorIndex

WEIGHTS = {"image": 1.0, "report": 1.0, "caption": 0.8, "text→image": 0.7, "keyword": 0.7}
STOP = set("a an the of in on and or to is are was were with for at by from as be this that it its what which who how do does show find me any cases case patient patients similar like".split())


def tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


def report_text(c: Case) -> str:
    """What the report index embeds: labels + the free-text report."""
    bits = [c.diagnosis, c.modality, c.body_part, c.sequence, c.location or "", c.report]
    return " | ".join(b for b in bits if b)


class Library:
    def __init__(self):
        self.img_emb = get_image_embedder()
        self.txt_emb = get_text_embedder()
        self.images = VectorIndex(settings.index_dir, "images", self.img_emb.id)
        self.reports = VectorIndex(settings.index_dir, "reports", self.txt_emb.id)
        self._bm25, self._bm25_ids = None, []
        self.lock = threading.Lock()

    @property
    def needs_reindex(self):
        return self.images.needs_reindex or self.reports.needs_reindex

    # ---------- indexing
    def add_cases(self, cases: list[Case]):
        if not cases:
            return
        self.images.add([c.id for c in cases], self.img_emb.embed_images([settings.data_dir / c.image_path for c in cases]))
        self.reports.add([c.id for c in cases], self.txt_emb.embed([report_text(c) for c in cases], query=False))
        self._bm25 = None

    def remove_cases(self, ids):
        self.images.remove(ids)
        self.reports.remove(ids)
        self._bm25 = None

    def rebuild(self, db, batch=16):
        self.images.reset()
        self.reports.reset()
        cases = db.scalars(select(Case).order_by(Case.id)).all()
        for i in range(0, len(cases), batch):
            self.add_cases(cases[i:i + batch])
        self._bm25 = None
        return len(cases)

    def _keyword(self, db):
        with self.lock:
            if self._bm25 is None:
                rows = db.execute(select(Case.id, Case.diagnosis, Case.location, Case.report)).all()
                self._bm25_ids = [r[0] for r in rows]
                docs = [tokens(f"{r[1]} {r[2] or ''} {r[3]}") for r in rows]
                self._bm25 = BM25Okapi(docs) if docs else None
            return self._bm25, self._bm25_ids

    # ---------- search
    def search(self, db, query_image=None, question=None, caption=None, k=None, filters=None, exclude_case_id=None):
        k = k or settings.top_k
        pool = max(20, k * 4)
        allowed = self._allowed(db, filters or {}, exclude_case_id)
        lists, img_scores, txt_scores = {}, {}, {}

        if query_image is not None:
            qv = self.img_emb.embed_images([query_image])[0]
            hits = [(i, s) for i, s in self.images.search(qv, pool, allowed) if s >= settings.min_image_score]
            lists["image"] = hits
            img_scores.update(dict(hits))

        if question:
            tv = self.txt_emb.embed([question], query=True)[0]
            hits = [(i, s) for i, s in self.reports.search(tv, pool, allowed) if s >= settings.min_text_score]
            lists["report"] = hits
            txt_scores.update(dict(hits))
            bm, ids = self._keyword(db)
            qt = tokens(question)
            if bm is not None and qt:
                sc = bm.get_scores(qt)
                best = max(sc) if len(sc) else 0
                kw = sorted(((ids[j], float(s)) for j, s in enumerate(sc) if best > 0 and s >= 0.5 * best and (allowed is None or ids[j] in allowed)),
                            key=lambda x: -x[1])[:pool]
                lists["keyword"] = kw
            if self.img_emb.cross_modal:
                xv = self.img_emb.embed_texts([question])[0]
                lists["text→image"] = self.images.search(xv, pool, allowed)

        if caption:
            cv = self.txt_emb.embed([caption], query=True)[0]
            hits = [(i, s) for i, s in self.reports.search(cv, pool, allowed) if s >= settings.min_text_score]
            lists["caption"] = hits
            for i, s in hits:
                txt_scores[i] = max(txt_scores.get(i, 0), s)

        fused = {}
        for name, hits in lists.items():
            for rank, (cid, _) in enumerate(hits, 1):
                fused.setdefault(cid, {"rrf": 0.0, "matched_by": []})
                fused[cid]["rrf"] += WEIGHTS[name] / (settings.rrf_k + rank)
                fused[cid]["matched_by"].append(name)
        order = sorted(fused, key=lambda c: -fused[c]["rrf"])[:k]
        if not order:
            return []
        cases = {c.id: c for c in db.scalars(select(Case).where(Case.id.in_(order))).all()}
        out = []
        for n, cid in enumerate(order, 1):
            c = cases.get(cid)
            if c is None:
                continue
            d = c.to_dict()
            d.update({"rank": n, "ref": f"C{n}", "rrf": round(fused[cid]["rrf"], 5), "matched_by": fused[cid]["matched_by"],
                      "image_similarity": round(img_scores[cid], 4) if cid in img_scores else None,
                      "text_similarity": round(txt_scores[cid], 4) if cid in txt_scores else None})
            out.append(d)
        return out

    def _allowed(self, db, filters, exclude_case_id):
        conds = []
        for field in ("diagnosis", "sequence", "modality", "body_part"):
            v = filters.get(field)
            if v:
                conds.append(getattr(Case, field) == v)
        if exclude_case_id:
            conds.append(Case.case_id != exclude_case_id)
        if not conds:
            return None
        return set(db.scalars(select(Case.id).where(*conds)).all())


@lru_cache(maxsize=1)
def get_library() -> Library:
    return Library()
