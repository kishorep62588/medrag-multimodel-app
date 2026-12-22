"""A small FAISS wrapper: exact cosine search (IndexFlatIP) keyed by the SQLite case id.

Two of these exist: one for image vectors, one for report-text vectors. Each remembers which embedding
model built it; if the model in .env changes, the index reports `needs_reindex` and starts empty,
because vectors from different models must never be mixed.
"""
import json
import threading
from pathlib import Path

import faiss
import numpy as np


class VectorIndex:
    def __init__(self, folder: Path, name: str, embedder_id: str):
        self.folder, self.name, self.embedder_id = Path(folder), name, embedder_id
        self.lock = threading.Lock()
        self.needs_reindex = False
        self.index = None
        self._load()

    @property
    def _paths(self):
        return self.folder / f"{self.name}.faiss", self.folder / f"{self.name}.json"

    def _load(self):
        fi, meta = self._paths
        if fi.exists() and meta.exists():
            m = json.loads(meta.read_text())
            if m.get("embedder_id") == self.embedder_id:
                self.index = faiss.read_index(str(fi))
                return
            self.needs_reindex = True                       # built with another model: don't use it

    def _new(self, dim):
        self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))

    def save(self):
        if self.index is None:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        fi, meta = self._paths
        faiss.write_index(self.index, str(fi))
        meta.write_text(json.dumps({"embedder_id": self.embedder_id, "dim": self.index.d, "count": self.index.ntotal}))

    @property
    def count(self):
        return 0 if self.index is None else self.index.ntotal

    def add(self, ids, vecs):
        vecs = np.ascontiguousarray(vecs, dtype=np.float32)
        with self.lock:
            if self.index is None:
                self._new(vecs.shape[1])
            self.index.remove_ids(np.array(ids, dtype=np.int64))   # replace if present
            self.index.add_with_ids(vecs, np.array(ids, dtype=np.int64))
            self.save()

    def remove(self, ids):
        with self.lock:
            if self.index is not None:
                self.index.remove_ids(np.array(ids, dtype=np.int64))
                self.save()

    def reset(self):
        with self.lock:
            self.index, self.needs_reindex = None, False
            for p in self._paths:
                p.unlink(missing_ok=True)

    def vector(self, id_):
        try:
            return self.index.reconstruct(int(id_))
        except Exception:
            return None

    def search(self, vec, k, allowed: set[int] | None = None):
        """Return [(case_id, cosine)] best first. With a filter, scores everything then filters
        (exact and fine for libraries up to ~100k cases)."""
        if self.index is None or self.index.ntotal == 0:
            return []
        q = np.ascontiguousarray(np.asarray(vec, dtype=np.float32).reshape(1, -1))
        n = self.index.ntotal if allowed is not None else min(k, self.index.ntotal)
        scores, ids = self.index.search(q, n)
        out = [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1 and (allowed is None or int(i) in allowed)]
        return out[:k]
