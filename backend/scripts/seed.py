"""Load a case library from a folder with cases.json + images (default: the synthetic sample).

    python -m scripts.seed                       # sample_data/cases
    python -m scripts.seed --folder my_cases     # your own: same cases.json format
    python -m scripts.seed --reset               # empty the library first
"""
import argparse
import json
import shutil
import uuid
from pathlib import Path

from app.config import settings
from app.db import Case, SessionLocal, init_db
from app.imaging import load_image, save_png
from app.retrieval import get_library

DEFAULT = Path(__file__).resolve().parents[2] / "sample_data" / "cases"
FIELDS = ("case_id", "diagnosis", "sequence", "modality", "body_part", "age", "sex", "location", "size_mm", "report", "synthetic")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=DEFAULT)
    ap.add_argument("--reset", action="store_true")
    a = ap.parse_args()
    if a.reset and settings.data_dir.exists():
        shutil.rmtree(settings.data_dir)
    init_db()
    db, lib = SessionLocal(), get_library()
    records = json.loads((a.folder / "cases.json").read_text())
    new = []
    for r in records:
        if db.query(Case).filter_by(case_id=r["case_id"]).first():
            continue
        p = a.folder / r["image"]
        rel = f"images/{uuid.uuid4().hex}.png"
        save_png(load_image(p.read_bytes(), p.name), settings.data_dir / rel)
        c = Case(image_path=rel, **{k: r.get(k) for k in FIELDS if r.get(k) is not None})
        db.add(c)
        new.append(c)
    db.commit()
    for i in range(0, len(new), 16):
        lib.add_cases(new[i:i + 16])
    print(f"added {len(new)} cases · image vectors {lib.images.count} ({lib.img_emb.id}) · report vectors {lib.reports.count} ({lib.txt_emb.id})")


if __name__ == "__main__":
    main()
