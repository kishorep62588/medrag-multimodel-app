"""Measure retrieval quality on the library itself (leave-one-out).

For every case, use its image as the query (excluding the case itself) and check whether the top-k
retrieved cases share its diagnosis. Also runs a few text questions. Prints precision@k and hit-rate@k.

    python -m scripts.evaluate --k 5
"""
import argparse
from collections import defaultdict

from sqlalchemy import select

from app.config import settings
from app.db import Case, SessionLocal, init_db
from app.retrieval import get_library

TEXT_QUERIES = {
    "ring-enhancing mass with necrotic centre and oedema": "Glioma",
    "extra-axial dural-based lesion with dural tail": "Meningioma",
    "sellar mass displacing the optic chiasm": "Pituitary adenoma",
    "normal brain without mass or enhancement": "No tumor",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--same-sequence", action="store_true", help="only compare with cases of the same sequence")
    a = ap.parse_args()
    init_db()
    db, lib = SessionLocal(), get_library()
    cases = db.scalars(select(Case)).all()
    prec, hit = defaultdict(list), defaultdict(list)
    for c in cases:
        filt = {"sequence": c.sequence} if a.same_sequence else {}
        res = lib.search(db, query_image=settings.data_dir / c.image_path, k=a.k, filters=filt, exclude_case_id=c.case_id)
        same = [r["diagnosis"] == c.diagnosis for r in res]
        prec[c.diagnosis].append(sum(same) / max(1, len(same)))
        hit[c.diagnosis].append(any(same))
    print(f"image -> image, leave-one-out, k={a.k}, model={lib.img_emb.id}")
    allp = [p for v in prec.values() for p in v]
    for d in sorted(prec):
        print(f"  {d:<18} precision@{a.k} {sum(prec[d]) / len(prec[d]):.2f}   hit@{a.k} {sum(hit[d]) / len(hit[d]):.2f}   n={len(prec[d])}")
    print(f"  {'ALL':<18} precision@{a.k} {sum(allp) / len(allp):.2f}")
    print(f"\ntext -> reports, k={a.k}, model={lib.txt_emb.id}")
    for q, want in TEXT_QUERIES.items():
        res = lib.search(db, question=q, k=a.k)
        p = sum(r["diagnosis"] == want for r in res) / max(1, len(res))
        print(f"  precision@{a.k} {p:.2f}  '{q}' -> {[r['diagnosis'] for r in res]}")


if __name__ == "__main__":
    main()
