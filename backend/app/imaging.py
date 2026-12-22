"""Load medical images into a clean, de-identified 8-bit PNG.

- PNG / JPG: converted to grayscale (MRI and CT are single-channel).
- DICOM (.dcm): pixel data is rescaled with the DICOM window (or a percentile window), and ONLY pixels are kept.
  No DICOM tags (names, IDs, dates) are copied into the PNG, so stored images carry no patient metadata.
"""
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

MAX_SIDE = 512


class ImageError(ValueError):
    pass


def _window(arr, center=None, width=None):
    arr = arr.astype(np.float32)
    if center is None or width is None or width <= 0:
        lo, hi = np.percentile(arr, [0.5, 99.5])           # robust auto-window
    else:
        lo, hi = center - width / 2, center + width / 2
    if hi <= lo:
        hi = lo + 1
    return (np.clip((arr - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def _first(v):
    try:
        return float(v[0]) if hasattr(v, "__len__") and not isinstance(v, str) else float(v)
    except Exception:
        return None


def load_dicom(data: bytes) -> Image.Image:
    try:
        import pydicom
    except ImportError as e:
        raise ImageError("DICOM support needs `pip install pydicom`") from e
    ds = pydicom.dcmread(io.BytesIO(data), force=True)
    arr = ds.pixel_array
    if arr.ndim == 3:                                       # multi-frame: take the middle slice
        arr = arr[arr.shape[0] // 2]
    arr = arr * float(getattr(ds, "RescaleSlope", 1) or 1) + float(getattr(ds, "RescaleIntercept", 0) or 0)
    img = _window(arr, _first(getattr(ds, "WindowCenter", None)), _first(getattr(ds, "WindowWidth", None)))
    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        img = 255 - img
    return Image.fromarray(img, "L")


def load_image(data: bytes, filename: str) -> Image.Image:
    ext = Path(filename).suffix.lower()
    if ext == ".dcm":
        img = load_dicom(data)
    else:
        try:
            img = Image.open(io.BytesIO(data))
            img = ImageOps.exif_transpose(img).convert("L")
        except Exception as e:
            raise ImageError(f"Could not read image {filename}: {e}") from e
    if min(img.size) < 32:
        raise ImageError("Image is too small (min 32 px)")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


def save_png(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")                           # fresh file: no EXIF / DICOM metadata


def png_bytes(path: Path) -> bytes:
    return Path(path).read_bytes()
