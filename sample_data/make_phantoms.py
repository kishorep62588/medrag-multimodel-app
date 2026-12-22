"""Generate a SYNTHETIC brain-MRI case library for testing the app.

Every image is a computer-drawn phantom, NOT a real patient scan, and every report is invented.
They only exist so the pipeline can be run and tested end to end. Replace them with your own
de-identified cases (see README) before drawing any conclusion.

Classes: glioma, meningioma, pituitary adenoma, no tumour.  Sequences: T1 post-contrast (T1c), FLAIR.

    python make_phantoms.py            # writes cases/ (library) and queries/ (held-out examples)
"""
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np

SIZE = 256
HERE = Path(__file__).parent
# Radiological convention: the patient's right is on the image's left.
LOBES = {"left frontal": (0.62, 0.32), "right frontal": (0.38, 0.32), "left parietal": (0.66, 0.55),
         "right parietal": (0.34, 0.55), "left temporal": (0.70, 0.68), "right temporal": (0.30, 0.68),
         "left occipital": (0.60, 0.78), "right occipital": (0.40, 0.78)}
MM_PER_PX = 0.9   # pretend pixel spacing, used to turn pixel radii into millimetres in the reports


def smooth_noise(rng, scale, sigma):
    n = rng.normal(0, 1, (SIZE, SIZE)).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), sigma)
    return n / (n.std() + 1e-6) * scale


def blob_mask(rng, cx, cy, r, irregular=0.0):
    """Filled blob; irregular > 0 makes a lobulated, infiltrative outline."""
    pts = []
    k = rng.integers(3, 7)
    phase = rng.uniform(0, 2 * math.pi, 3)
    for t in np.linspace(0, 2 * math.pi, 90, endpoint=False):
        rr = r * (1 + irregular * (0.35 * math.sin(k * t + phase[0]) + 0.2 * math.sin((k + 2) * t + phase[1])
                                   + 0.15 * math.sin(2 * t + phase[2])))
        pts.append((cx + rr * math.cos(t), cy + rr * math.sin(t)))
    m = np.zeros((SIZE, SIZE), np.uint8)
    cv2.fillPoly(m, [np.int32(np.round(pts))], 255, lineType=cv2.LINE_AA)
    return m.astype(np.float32) / 255


def head(rng, seq, shift=0.0):
    """Return (image, brain_mask) for a normal axial slice. shift moves the midline (mass effect)."""
    img = np.zeros((SIZE, SIZE), np.float32)
    cx, cy = SIZE / 2 + rng.normal(0, 2), SIZE / 2 + rng.normal(0, 2)
    ax, ay = rng.uniform(92, 100), rng.uniform(112, 120)
    ang = rng.normal(0, 4)
    def ell(scale, val):
        m = np.zeros_like(img)
        cv2.ellipse(m, (int(cx), int(cy)), (int(ax * scale), int(ay * scale)), ang, 0, 360, 1.0, -1, cv2.LINE_AA)
        return m
    scalp, skull, brain = ell(1.0, 1), ell(0.93, 1), ell(0.86, 1)
    fat = 0.85 if seq == "T1c" else 0.55
    img += scalp * fat
    img = img * (1 - skull) + skull * 0.08                      # cortical bone is dark on MRI
    gm = 0.55 if seq == "T1c" else 0.62
    img = img * (1 - brain) + brain * (gm + smooth_noise(rng, 0.05, 3))
    # white matter core, slightly different signal
    wm = ell(0.62, 1) * (0.08 if seq == "T1c" else -0.06)
    img += cv2.GaussianBlur(wm, (0, 0), 6) * brain
    # lateral ventricles (butterfly) and midline
    csf = 0.12 if seq in ("T1c", "FLAIR") else 0.95
    vx = cx + shift
    for side in (-1, 1):
        v = np.zeros_like(img)
        cv2.ellipse(v, (int(vx + side * 13), int(cy - 6)), (int(rng.uniform(7, 10)), int(rng.uniform(26, 32))), side * 12, 0, 360, 1.0, -1, cv2.LINE_AA)
        img = img * (1 - v) + v * csf
    cv2.line(img, (int(vx), int(cy - ay * 0.84)), (int(vx), int(cy - 40)), 0.25, 1, cv2.LINE_AA)
    # sulci: thin dark streaks near the cortex
    edge = cv2.GaussianBlur(ell(0.86, 1) - ell(0.78, 1), (0, 0), 1.5)
    img -= np.clip(edge * smooth_noise(rng, 1, 1.2), 0, None) * 0.25
    return img, brain, (cx, cy, ax, ay)


def add_glioma(rng, img, brain, seq, geom):
    lobe = rng.choice(list(LOBES))
    fx, fy = LOBES[lobe]
    cx, cy = geom[0] - geom[2] * 0.86 + fx * geom[2] * 1.72, geom[1] - geom[3] * 0.86 + fy * geom[3] * 1.72
    r = rng.uniform(13, 24)
    edema = cv2.GaussianBlur(blob_mask(rng, cx, cy, r * 1.9, 0.5), (0, 0), 4) * brain
    mass = blob_mask(rng, cx, cy, r, 0.45) * brain
    core = blob_mask(rng, cx + rng.normal(0, 2), cy + rng.normal(0, 2), r * 0.55, 0.3) * brain
    if seq == "T1c":
        img = img - edema * 0.12
        rim = np.clip(mass - core, 0, 1)
        img = img * (1 - mass) + mass * 0.5
        img += rim * 0.42 + core * -0.3          # ring enhancement, necrotic centre
    else:  # FLAIR: bright vasogenic oedema, heterogeneous tumour
        img = img + edema * 0.38 + mass * 0.12 - core * 0.15
    size_mm = round(2 * r * MM_PER_PX)
    return img, {"location": lobe, "size_mm": size_mm, "edema": "marked", "enhancement": "irregular ring"}


def add_meningioma(rng, img, brain, seq, geom):
    cx0, cy0, ax, ay = geom
    t = rng.uniform(0, 2 * math.pi)
    rx, ry = ax * 0.86, ay * 0.86
    bx, by = cx0 + rx * math.cos(t), cy0 + ry * math.sin(t)     # on the inner table of the skull
    r = rng.uniform(12, 22)
    cx, cy = bx - (r * 0.75) * math.cos(t), by - (r * 0.75) * math.sin(t)
    mass = blob_mask(rng, cx, cy, r, 0.05) * brain
    tail = np.zeros_like(img)
    a1, a2 = t - 0.35, t + 0.35
    cv2.ellipse(tail, (int(cx0), int(cy0)), (int(rx), int(ry)), 0, math.degrees(a1), math.degrees(a2), 1.0, 2, cv2.LINE_AA)
    edema = cv2.GaussianBlur(blob_mask(rng, cx, cy, r * 1.35, 0.1), (0, 0), 4) * brain
    if seq == "T1c":
        img = img * (1 - mass) + mass * 0.93 + tail * 0.35 * brain  # avid homogeneous enhancement, dural tail
    else:
        img = img * (1 - mass) + mass * 0.62 + edema * 0.12
    side = "left" if math.cos(t) > 0 else "right"   # image right = patient left
    region = "convexity" if abs(math.sin(t)) < 0.75 else ("frontal" if math.sin(t) < 0 else "occipital")
    return img, {"location": f"{side} {region}", "size_mm": round(2 * r * MM_PER_PX), "edema": "mild", "enhancement": "homogeneous, dural tail"}


def add_pituitary(rng, img, brain, seq, geom):
    cx, cy = geom[0] + rng.normal(0, 1.5), geom[1] - geom[3] * 0.33 + rng.normal(0, 2)
    r = rng.uniform(6, 13)
    mass = blob_mask(rng, cx, cy, r, 0.08)
    if seq == "T1c":
        img = img * (1 - mass) + mass * (0.80 + smooth_noise(rng, 0.04, 2))
    else:
        img = img * (1 - mass) + mass * 0.68
    kind = "macroadenoma" if 2 * r * MM_PER_PX >= 10 else "microadenoma"
    return img, {"location": "sellar / suprasellar, midline", "size_mm": round(2 * r * MM_PER_PX), "edema": "none", "enhancement": "moderate", "subtype": kind}


def finish(rng, img, seq):
    img = img * rng.uniform(0.9, 1.1) + rng.normal(0, 0.012, img.shape)   # scanner gain + noise
    img = np.clip(img, 0, 1)
    out = (img * 255).astype(np.uint8)
    cv2.putText(out, "SYNTHETIC", (6, SIZE - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.35, 120, 1, cv2.LINE_AA)
    cv2.putText(out, seq, (SIZE - 44, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, 160, 1, cv2.LINE_AA)
    return out


REPORTS = {
    "glioma": ("Intra-axial {enh}-enhancing mass in the {loc} lobe measuring approximately {s} mm, with {ed} surrounding "
               "T2/FLAIR hyperintensity consistent with vasogenic oedema and a central non-enhancing (necrotic) component. "
               "Mild mass effect on the adjacent lateral ventricle.",
               "Appearance most consistent with a high-grade glial neoplasm (glioma)."),
    "meningioma": ("Extra-axial, well-circumscribed, dural-based lesion along the {loc} measuring approximately {s} mm with "
                   "{enh} enhancement. {ed} adjacent parenchymal oedema. No restricted diffusion described.",
                   "Findings most consistent with a meningioma."),
    "pituitary": ("Well-defined {sub} in the {loc} region measuring approximately {s} mm with {enh} enhancement. "
                  "Optic chiasm {chi}. Cavernous sinuses appear unremarkable.",
                  "Pituitary adenoma ({sub})."),
    "no tumor": ("Normal grey-white matter differentiation. Ventricles and sulci are age-appropriate. "
                 "No mass, mass effect or abnormal enhancement. No midline shift.",
                 "No intracranial mass identified."),
}
LABEL = {"glioma": "Glioma", "meningioma": "Meningioma", "pituitary": "Pituitary adenoma", "no tumor": "No tumor"}


def make_case(rng, cls, seq, case_id):
    shift = rng.uniform(3, 7) * rng.choice([-1, 1]) if cls == "glioma" else 0.0
    img, brain, geom = head(rng, seq, shift)
    meta = {"location": "", "size_mm": None, "edema": "none", "enhancement": "none"}
    if cls == "glioma":
        img, meta = add_glioma(rng, img, brain, seq, geom)
    elif cls == "meningioma":
        img, meta = add_meningioma(rng, img, brain, seq, geom)
    elif cls == "pituitary":
        img, meta = add_pituitary(rng, img, brain, seq, geom)
    out = finish(rng, img, seq)
    find, imp = REPORTS[cls]
    findings = find.format(loc=meta.get("location", ""), s=meta.get("size_mm"), ed=meta.get("edema", "").capitalize() if cls == "meningioma" else meta.get("edema"),
                           enh=meta.get("enhancement", ""), sub=meta.get("subtype", ""),
                           chi="mildly displaced superiorly" if meta.get("subtype") == "macroadenoma" else "not compressed")
    impression = imp.format(sub=meta.get("subtype", ""))
    age = int(rng.integers(24, 78))
    report = (f"SYNTHETIC CASE - NOT A REAL PATIENT\nExam: MRI brain, axial {seq}.\n"
              f"FINDINGS: {findings}\nIMPRESSION: {impression}")
    record = {"case_id": case_id, "diagnosis": LABEL[cls], "sequence": seq, "modality": "MRI", "body_part": "Brain",
              "age": age, "sex": str(rng.choice(["F", "M"])), "location": meta.get("location") or None,
              "size_mm": meta.get("size_mm"), "report": report, "synthetic": True}
    return out, record


def build(out_dir, n_per_class, prefix, seed):
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    records, i = [], 0
    for cls in ["glioma", "meningioma", "pituitary", "no tumor"]:
        for k in range(n_per_class):
            seq = "FLAIR" if k % 3 == 2 else "T1c"
            i += 1
            cid = f"{prefix}-{i:03d}"
            img, rec = make_case(rng, cls, seq, cid)
            rec["image"] = f"{cid}.png"
            cv2.imwrite(str(out_dir / rec["image"]), img)
            records.append(rec)
    (out_dir / "cases.json").write_text(json.dumps(records, indent=2))
    return records


if __name__ == "__main__":
    lib = build(HERE / "cases", 15, "SYN", seed=7)
    q = build(HERE / "queries", 2, "QRY", seed=99)
    print(f"library: {len(lib)} cases  ·  held-out queries: {len(q)}")
