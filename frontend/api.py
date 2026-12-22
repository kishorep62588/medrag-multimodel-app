"""Thin client for the FastAPI backend. BACKEND_URL defaults to http://localhost:8000."""
import json
import os
from functools import lru_cache

import requests

BACKEND = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
TIMEOUT = 120


class ApiError(RuntimeError):
    pass


def _check(r):
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except Exception:
            detail = r.text
        raise ApiError(f"{r.status_code}: {detail}")
    return r.json()


def health():
    return _check(requests.get(f"{BACKEND}/api/health", timeout=10))


def options():
    return _check(requests.get(f"{BACKEND}/api/options", timeout=10))


def cases(diagnosis=None, sequence=None):
    return _check(requests.get(f"{BACKEND}/api/cases", params={"diagnosis": diagnosis, "sequence": sequence}, timeout=30))


def add_case(file_name, file_bytes, fields: dict):
    files = {"image": (file_name, file_bytes, "application/octet-stream")}
    data = {k: str(v) for k, v in fields.items() if v not in (None, "")}
    return _check(requests.post(f"{BACKEND}/api/cases", files=files, data=data, timeout=TIMEOUT))


def delete_case(cid):
    return _check(requests.delete(f"{BACKEND}/api/cases/{cid}", timeout=30))


def reindex():
    return _check(requests.post(f"{BACKEND}/api/reindex", timeout=600))


def history(limit=20):
    return _check(requests.get(f"{BACKEND}/api/history", params={"limit": limit}, timeout=30))


@lru_cache(maxsize=512)
def image_bytes(url: str) -> bytes:
    """Fetch an image the backend serves under /files (cached: library images never change)."""
    r = requests.get(BACKEND + url, timeout=30)
    r.raise_for_status()
    return r.content


def analyze_stream(image_name=None, image_bytes_=None, question=None, k=5, sequence=None, exclude_case_id=None):
    """Yield the backend's Server-Sent Events as dicts: query, cases, token..., done | error | warning."""
    files = {"image": (image_name, image_bytes_, "application/octet-stream")} if image_bytes_ else None
    data = {"question": question or "", "k": str(k)}
    if sequence:
        data["sequence"] = sequence
    if exclude_case_id:
        data["exclude_case_id"] = exclude_case_id
    with requests.post(f"{BACKEND}/api/analyze", files=files, data=data, stream=True, timeout=TIMEOUT) as r:
        if r.status_code >= 400:
            _check(r)
        for line in r.iter_lines(decode_unicode=True):
            if line and line.startswith("data: "):
                yield json.loads(line[6:])
