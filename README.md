# MedRAG: multimodal RAG for medical images (Streamlit + FastAPI)

Upload a scan (for example a brain MRI slice with a tumour) and/or ask a question. The app answers with **text and images**:

- **Images:** the most similar cases from *your* reference library (image + report + labels), with similarity scores.
- **Text:** a written comparison that cites those cases as `[C1]`, `[C2]`… (Gemini or a local vision model), or a structured retrieval summary when no LLM is configured.

> **Decision support only, not a diagnosis.** Every image shown is a real library case you can trace back. A qualified radiologist must review the images. Use only de-identified data you are allowed to use.

```
Streamlit (8501) ──HTTP/SSE──▶ FastAPI (8000)
                                 ├── SQLite: cases (image path, report, labels), analysis history
                                 ├── FAISS "images": image embeddings  ── image→image, text→image
                                 ├── FAISS "reports": report embeddings + BM25 ── text→report
                                 ├── Embeddings: gemini-embedding-2 | MedSigLIP | BiomedCLIP | CLIP | classic
                                 └── Answer: Gemini | Ollama vision model | extractive (no LLM)
```

## 1. Run it

Python 3.11+.

```bash
# backend
cd backend
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                      # add GOOGLE_API_KEY, pick providers
python -m scripts.seed --reset                            # loads sample_data/cases (synthetic)
uvicorn app.main:app --reload --port 8000                 # API docs: http://localhost:8000/docs

# frontend (second terminal)
cd frontend
pip install -r requirements.txt
streamlit run app.py                                      # http://localhost:8501
```

Set `BACKEND_URL` if the API is not on `http://localhost:8000`.

Tests: `cd backend && pytest` (9 tests; no API key needed).

## 2. Choose the models (`backend/.env`)

| Setting | Options | Notes |
|---|---|---|
| `IMAGE_EMBEDDING_PROVIDER` | `gemini` (default), `medsiglip`, `biomedclip`, `clip`, `classic` | All except `classic` put text and images in one space, so a question can find images directly |
| `TEXT_EMBEDDING_PROVIDER` | `gemini` (default), `sentence-transformers` | Embeds the reports |
| `LLM_PROVIDER` | `gemini` (default), `ollama`, `extractive` | Writes the comparison; sees the query image and up to `MAX_LLM_IMAGES` case images |
| `GEMINI_CHAT_MODEL` | e.g. `gemini-3.8-flash` | Check the current list at ai.google.dev/gemini-api/docs/models |
| `GEMINI_EMBEDDING_MODEL` / `_DIM` | `gemini-embedding-2`, 768 / 1536 / 3072 | Multimodal; one image per request in this app |

Local, nothing leaves the machine: `IMAGE_EMBEDDING_PROVIDER=medsiglip`, `TEXT_EMBEDDING_PROVIDER=sentence-transformers`, `LLM_PROVIDER=ollama` with a vision model you have pulled (`OLLAMA_MODEL`).

- **MedSigLIP** (`google/medsiglip-448`) is gated on Hugging Face: accept the Health AI Developer Foundations terms on the model page and set `HF_TOKEN`.
- **BiomedCLIP** needs `pip install open_clip_torch`.

After changing an embedding model, click **Rebuild index** on the Case library page (or `POST /api/reindex`). The app refuses to mix vectors from two models and shows a warning until you rebuild.

**Tested here:** `classic` + `sentence-transformers` + `extractive`, and the Gemini embedder with a mocked client. The Gemini, MedSigLIP, BiomedCLIP, CLIP and Ollama paths could not be run in the build environment (no API key, no model downloads), so try them on your machine first.

## 3. Use your own cases

Create a folder with your images and a `cases.json`:

```json
[{"case_id": "HOSP-0001", "image": "HOSP-0001.png", "diagnosis": "Meningioma", "sequence": "T1c",
  "modality": "MRI", "body_part": "Brain", "age": 54, "sex": "F", "location": "left convexity",
  "size_mm": 28, "report": "FINDINGS: ... IMPRESSION: ..."}]
```

Then run `python -m scripts.seed --reset --folder path/to/folder`, or add cases one at a time on the Case library page.

- PNG, JPG and DICOM (`.dcm`) are accepted.
- DICOM pixels are windowed and saved as PNG. **No DICOM tags are stored**, so names, IDs and dates are dropped.
- Still de-identify reports and case ids yourself, and remove burned-in text from images.
- Public brain-tumour MRI datasets exist (for example on Figshare, Kaggle, and BraTS). Check each one's licence and terms before use.

### Sample data

`sample_data/` contains **synthetic phantoms**, not patient scans. `make_phantoms.py` draws 60 library cases and 8 held-out queries across four classes (glioma, meningioma, pituitary adenoma, no tumour) and two sequences (T1c, FLAIR), with invented reports. They exist only to run and test the pipeline.

## 4. How an analysis works

1. **Query:** an image (uploaded, or a DICOM converted to PNG), a question, or both.
2. **Describe (optional):** with an LLM, the image gets a short findings-style description. It is used to search the reports too.
3. **Retrieve:** up to five ranked lists, merged with Reciprocal Rank Fusion:
   - `image`: query image → case images
   - `text→image`: question → case images (multimodal models only)
   - `report`: question → reports
   - `keyword`: BM25 on reports
   - `caption`: description → reports

   Filters: sequence, diagnosis, and excluding a case id (so a library case doesn't find itself).
4. **Generate:** the LLM gets the query image, the question and the top cases, each with its report and image (up to 4 images). It writes a comparison with `[Cn]` citations and no definitive diagnosis.
5. **Respond:** an SSE stream sends `query` → `cases` → `token`… → `done`. Streamlit shows the case images first, then streams the text. Every analysis is saved in the History page.

Measure retrieval on your own library with `python -m scripts.evaluate --k 5` (leave-one-out precision@k by diagnosis).

On the synthetic library:

| Search | Precision@5 |
|---|---|
| Classic pixel features | 0.28 (chance is 0.25) |
| Classic deviation features | 0.45 |
| Text questions → reports (MiniLM) | 1.00 |

This is why learned medical image embeddings matter. Evaluate them on your own data.

## 5. API

| Method | Path | |
|---|---|---|
| GET | `/api/health` | models in use, vector counts, `needs_reindex` |
| GET / POST | `/api/cases` | list (filters) / add a case (multipart: `image` + fields) |
| GET / DELETE | `/api/cases/{id}` | one case / delete it and its vectors |
| POST | `/api/reindex` | re-embed all cases with the current models |
| POST | `/api/search` | retrieval only → JSON results |
| POST | `/api/analyze` | retrieval + answer → SSE stream |
| GET | `/api/history` | past analyses |

## 6. Layout

```
backend/app/  config.py  db.py  imaging.py (PNG/JPG/DICOM)  embeddings.py  vectorindex.py
              retrieval.py (hybrid + RRF)  analyze.py (prompt, LLM, extractive)  main.py (API)
backend/scripts/  seed.py  evaluate.py
frontend/     app.py  api.py  views/analyze.py  views/library.py  views/history.py
sample_data/  make_phantoms.py  cases/  queries/
```

## 7. Before real clinical use

- Add authentication and audit logging.
- Run it only inside your institution's network.
- Get governance and ethics approval for the data.
- Validate retrieval quality per modality and sequence on held-out cases.
- Never present the output as a diagnosis.
