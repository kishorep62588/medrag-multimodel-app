"""End-to-end API tests. They need no API key: classic image features, a local text model
(or a deterministic fake if it can't be downloaded) and either the extractive mode or a fake vision LLM."""
import io
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

TMP = tempfile.mkdtemp(prefix="medrag-test-")
os.environ.update({"DATA_DIR": TMP, "IMAGE_EMBEDDING_PROVIDER": "classic", "TEXT_EMBEDDING_PROVIDER": "sentence-transformers",
                   "LLM_PROVIDER": "extractive", "GOOGLE_API_KEY": ""})

SAMPLE = Path(__file__).resolve().parents[2] / "sample_data"

from app import embeddings as E  # noqa: E402


class FakeText(E.TextEmbedder):
    """Bag-of-words hashing: deterministic, offline. Used only if the real model can't be loaded."""
    id = "fake-text"

    def embed(self, texts, query=False):
        out = np.zeros((len(texts), 256), np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, hash(w) % 256] += 1
        return E.l2n(out)


try:
    E.get_text_embedder()
except Exception:
    E.get_text_embedder.cache_clear()
    E.TEXT_PROVIDERS["sentence-transformers"] = FakeText

from fastapi.testclient import TestClient  # noqa: E402

from app import analyze as A  # noqa: E402
from app.main import app  # noqa: E402

client = TestClient(app)
CASES = json.loads((SAMPLE / "cases" / "cases.json").read_text())


def upload(rec):
    data = (SAMPLE / "cases" / rec["image"]).read_bytes()
    fields = {k: str(rec[k]) for k in ("case_id", "diagnosis", "report", "sequence", "location", "size_mm", "age", "sex") if rec.get(k) is not None}
    fields["synthetic"] = "true"
    return client.post("/api/cases", files={"image": (rec["image"], data, "image/png")}, data=fields)


@pytest.fixture(scope="module", autouse=True)
def seeded():
    for rec in CASES[::3]:                       # 20 cases, all four diagnoses (all T1c)
        assert upload(rec).status_code == 201
    yield


def sse_events(resp):
    return [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")]


def test_health_and_library():
    h = client.get("/api/health").json()
    assert h["cases"] == 20 and h["image_vectors"] == 20 and h["report_vectors"] == 20
    assert h["text_to_image"] is False and h["needs_reindex"] is False
    assert len(client.get("/api/cases", params={"diagnosis": "Glioma"}).json()) == 5


def test_gemini_text_embedding_retries_short_batch(monkeypatch):
    embedder = E.GeminiEmbedder.__new__(E.GeminiEmbedder)
    batch_sizes = []

    def fake_embed(contents):
        batch_sizes.append(len(contents))
        return [[1.0, 0.0]] if len(contents) > 1 else [[0.0, 1.0]]

    monkeypatch.setattr(embedder, "_embed", fake_embed)
    vectors = embedder.embed_texts(["first", "second"], query=False)

    assert batch_sizes == [2, 1, 1]
    assert vectors.shape == (2, 2)
    assert np.allclose(vectors, [[0.0, 1.0], [0.0, 1.0]])


def test_upload_validation():
    assert upload(CASES[0]).status_code == 409                       # duplicate case_id
    r = client.post("/api/cases", files={"image": ("x.gif", b"GIF89a", "image/gif")}, data={"case_id": "X", "diagnosis": "Other"})
    assert r.status_code == 415
    r = client.post("/api/cases", files={"image": ("x.png", b"not a png", "image/png")}, data={"case_id": "Y", "diagnosis": "Other"})
    assert r.status_code == 422


def test_image_search_returns_images_and_excludes_self():
    rec = CASES[0]
    data = (SAMPLE / "cases" / rec["image"]).read_bytes()
    r = client.post("/api/search", files={"image": ("q.png", data, "image/png")}, data={"k": "5"}).json()
    assert r["results"][0]["case_id"] == rec["case_id"] and r["results"][0]["image_similarity"] > 0.99
    r = client.post("/api/search", files={"image": ("q.png", data, "image/png")}, data={"k": "5", "exclude_case_id": rec["case_id"]}).json()
    assert rec["case_id"] not in [x["case_id"] for x in r["results"]]
    for x in r["results"]:
        assert x["image_url"].startswith("/files/images/") and client.get(x["image_url"]).status_code == 200
        assert "image" in x["matched_by"]


def test_text_search_and_filters():
    r = client.post("/api/search", data={"question": "dural-based extra-axial lesion with dural tail", "k": "3"}).json()
    assert r["results"][0]["diagnosis"] == "Meningioma"
    r = client.post("/api/search", data={"question": "enhancing lesion with oedema", "sequence": "T1c", "k": "10"}).json()
    assert r["results"] and all(x["sequence"] == "T1c" for x in r["results"])
    assert client.post("/api/search", data={}).status_code == 422


def test_analyze_extractive_stream_and_history():
    q = json.loads((SAMPLE / "queries" / "cases.json").read_text())[0]
    data = (SAMPLE / "queries" / q["image"]).read_bytes()
    r = client.post("/api/analyze", files={"image": ("q.png", data, "image/png")}, data={"question": "Which cases look similar?"})
    ev = sse_events(r)
    types = [e["type"] for e in ev]
    assert types[0] == "query" and types[1] == "cases" and types[-1] == "done" and "token" in types
    assert ev[0]["query_image_url"].startswith("/files/queries/")
    text = "".join(e["text"] for e in ev if e["type"] == "token")
    assert "not a diagnosis" in text and "[C1]" in text
    hist = client.get("/api/history").json()
    assert hist[0]["id"] == ev[-1]["analysis_id"] and hist[0]["results"]


def test_llm_receives_query_image_and_case_images(monkeypatch):
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage
    seen = []

    class Spy(GenericFakeChatModel):
        def _stream(self, messages, *a, **kw):
            seen.append(messages)
            yield from super()._stream(messages, *a, **kw)

        def invoke(self, messages, *a, **kw):              # used for the query-image description
            seen.append(messages)
            return AIMessage("Well-circumscribed bright extra-axial lesion at the convexity.")

    spy = Spy(messages=iter([AIMessage("The closest cases are meningiomas [C1]. " + A.DISCLAIMER)]))
    monkeypatch.setattr(A, "get_chat_model", lambda: spy)
    rec = next(c for c in CASES if c["diagnosis"] == "Meningioma")
    data = (SAMPLE / "cases" / rec["image"]).read_bytes()
    ev = sse_events(client.post("/api/analyze", files={"image": ("q.png", data, "image/png")}, data={"k": "5"}))
    assert ev[0]["caption"].startswith("Well-circumscribed")
    assert "".join(e["text"] for e in ev if e["type"] == "token").startswith("The closest cases")
    content = seen[-1][1].content
    n_images = sum(1 for p in content if p.get("type") == "image_url")
    assert n_images == 1 + 4                                  # the query + MAX_LLM_IMAGES case images
    text = "".join(p.get("text", "") for p in content)
    assert "REFERENCE CASES" in text and "SYNTHETIC" in text and "[C1]" in text
    assert "DO NOT give a definitive diagnosis" in seen[-1][0].content


def test_dicom_upload_is_deidentified():
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    arr = (np.asarray(Image.open(SAMPLE / "cases" / CASES[1]["image"]).convert("L"), dtype=np.uint16) * 8)
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = Dataset()
    ds.file_meta = meta
    ds.PatientName, ds.PatientID = "Test^Patient", "12345"
    ds.Rows, ds.Columns = arr.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    ds.PixelData = arr.tobytes()
    buf = io.BytesIO()
    pydicom.dcmwrite(buf, ds, enforce_file_format=True)
    r = client.post("/api/cases", files={"image": ("scan.dcm", buf.getvalue(), "application/dicom")}, data={"case_id": "DCM-1", "diagnosis": "Other"})
    assert r.status_code == 201, r.text
    png = client.get(r.json()["image_url"]).content
    assert b"Test^Patient" not in png and b"12345" not in png
    client.delete(f"/api/cases/{r.json()['id']}")


def test_delete_and_reindex():
    cid = client.get("/api/cases").json()[-1]["id"]
    assert client.delete(f"/api/cases/{cid}").status_code == 200
    h = client.get("/api/health").json()
    assert h["image_vectors"] == h["cases"] == 19
    assert client.post("/api/reindex").json()["reindexed"] == 19


def test_gemini_embedder_sends_one_image_per_request(monkeypatch):
    calls = []

    class FakeModels:
        def embed_content(self, model, contents, config):
            calls.append((model, contents, config.output_dimensionality))
            return type("R", (), {"embeddings": [type("V", (), {"values": list(np.ones(768))})() for _ in contents]})()

    class FakeClient:
        def __init__(self, api_key):
            self.models = FakeModels()

    import google.genai
    monkeypatch.setattr(google.genai, "Client", FakeClient)
    monkeypatch.setattr(E.settings, "google_api_key", "test")
    g = E.GeminiEmbedder()
    v = g.embed_images([SAMPLE / "cases" / CASES[0]["image"], SAMPLE / "cases" / CASES[1]["image"]])
    assert v.shape == (2, 768) and abs(np.linalg.norm(v[0]) - 1) < 1e-5
    assert len(calls) == 2 and calls[0][0] == "gemini-embedding-2" and calls[0][2] == 768
    t = g.embed_texts(["glioma"])
    assert calls[-1][1][0].startswith("task: search result | query:") and t.shape == (1, 768)
