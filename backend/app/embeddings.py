"""Embedding models, switchable in .env.

Image index (IMAGE_EMBEDDING_PROVIDER)            text → image search?
  gemini      gemini-embedding-2 (API, multimodal)   yes, same space
  medsiglip   google/medsiglip-448 (local, medical)  yes, same space
  biomedclip  BiomedCLIP (local, biomedical)         yes, same space
  clip        CLIP ViT-B/32 (local, general)         yes, same space
  classic     hand-crafted pixel features (offline)  no  (baseline, needs no model download)

Report index (TEXT_EMBEDDING_PROVIDER): gemini (gemini-embedding-2) | sentence-transformers.
Every vector is L2-normalised, so inner product = cosine similarity.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .config import settings


class MissingKeyError(RuntimeError):
    pass


def l2n(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def _rgb(path):
    return Image.open(path).convert("RGB")


class ImageEmbedder:
    id = "base"
    cross_modal = True            # can embed text into the same space as images

    def embed_images(self, paths: list[Path]) -> np.ndarray: ...
    def embed_texts(self, texts: list[str]) -> np.ndarray: ...


# ---------------------------------------------------------------- Gemini (API)
def _genai_client():
    if not settings.google_api_key:
        raise MissingKeyError("Set GOOGLE_API_KEY in backend/.env to use Gemini (or switch provider).")
    from google import genai
    return genai.Client(api_key=settings.google_api_key)


class GeminiEmbedder(ImageEmbedder):
    """gemini-embedding-2: images and text in one space. Outputs below 3072 dims come back normalised."""

    def __init__(self):
        self.client = _genai_client()
        self.model, self.dim = settings.gemini_embedding_model, settings.gemini_embedding_dim
        self.id = f"gemini:{self.model}:{self.dim}"

    def _embed(self, contents):
        from google.genai import types
        res = self.client.models.embed_content(model=self.model, contents=contents,
                                               config=types.EmbedContentConfig(output_dimensionality=self.dim))
        return [e.values for e in res.embeddings]

    def embed_images(self, paths):
        from google.genai import types
        out = []
        for p in paths:                                    # one image per request = one vector per image
            part = types.Part.from_bytes(data=Path(p).read_bytes(), mime_type="image/png")
            out.extend(self._embed([part]))
        return l2n(out)

    def embed_texts(self, texts, query=True):
        # gemini-embedding-2 takes task prefixes in the text instead of a task_type parameter
        fmt = (lambda t: f"task: search result | query: {t}") if query else (lambda t: f"title: none | text: {t}")
        contents = [fmt(t) for t in texts]
        vectors = self._embed(contents)
        if len(vectors) != len(contents):
            vectors = []
            for content in contents:
                result = self._embed([content])
                if len(result) != 1:
                    raise RuntimeError("Gemini returned an unexpected number of text embeddings")
                vectors.append(result[0])
        return l2n(vectors)


# ---------------------------------------------------------------- MedSigLIP (local, medical)
class MedSigLIPEmbedder(ImageEmbedder):
    """google/medsiglip-448 via transformers. Gated on Hugging Face: accept the terms and set HF_TOKEN."""

    def __init__(self):
        import torch
        from transformers import AutoModel, AutoProcessor
        self.torch = torch
        self.model = AutoModel.from_pretrained(settings.medsiglip_model).to(settings.device).eval()
        self.proc = AutoProcessor.from_pretrained(settings.medsiglip_model)
        self.id = f"medsiglip:{settings.medsiglip_model}"

    def embed_images(self, paths):
        with self.torch.no_grad():
            inp = self.proc(images=[_rgb(p) for p in paths], return_tensors="pt").to(settings.device)
            return l2n(self.model.get_image_features(**inp).cpu().numpy())

    def embed_texts(self, texts, query=True):
        with self.torch.no_grad():
            inp = self.proc(text=texts, padding="max_length", truncation=True, max_length=64, return_tensors="pt").to(settings.device)
            return l2n(self.model.get_text_features(**inp).cpu().numpy())


# ---------------------------------------------------------------- BiomedCLIP (local, biomedical)
class BiomedCLIPEmbedder(ImageEmbedder):
    def __init__(self):
        import torch
        from open_clip import create_model_from_pretrained, get_tokenizer
        self.torch = torch
        self.model, self.preprocess = create_model_from_pretrained(settings.biomedclip_model)
        self.model = self.model.to(settings.device).eval()
        self.tok = get_tokenizer(settings.biomedclip_model)
        self.id = f"biomedclip:{settings.biomedclip_model}"

    def embed_images(self, paths):
        with self.torch.no_grad():
            x = self.torch.stack([self.preprocess(_rgb(p)) for p in paths]).to(settings.device)
            return l2n(self.model.encode_image(x).cpu().numpy())

    def embed_texts(self, texts, query=True):
        with self.torch.no_grad():
            return l2n(self.model.encode_text(self.tok(texts, context_length=256).to(settings.device)).cpu().numpy())


# ---------------------------------------------------------------- CLIP (local, general purpose)
class ClipEmbedder(ImageEmbedder):
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(settings.clip_model, device=settings.device)
        self.id = f"clip:{settings.clip_model}"

    def embed_images(self, paths):
        return l2n(self.model.encode([_rgb(p) for p in paths], normalize_embeddings=True))

    def embed_texts(self, texts, query=True):
        return l2n(self.model.encode(texts, normalize_embeddings=True))


# ---------------------------------------------------------------- classic features (no model)
class ClassicEmbedder(ImageEmbedder):
    """Transparent baselines that need no model download (image-to-image only).

    CLASSIC_FEATURES=pixels     32x32 thumbnail + intensity histogram + HOG edges: describes the whole picture
                                (head shape, sequence), so it mostly ignores the lesion.
    CLASSIC_FEATURES=deviation  (default) how much each region differs from the median brain signal, bright and
                                dark separately, + a histogram of those deviations: focuses on focal abnormalities.
    Both are teaching baselines. Learned medical embeddings (MedSigLIP, BiomedCLIP, Gemini) are the real option.
    """
    cross_modal = False

    def __init__(self):
        import os
        self.kind = os.getenv("CLASSIC_FEATURES", "deviation")
        self.id = f"classic:{self.kind}"

    @staticmethod
    def _n(x):
        return x / (np.linalg.norm(x) + 1e-6)

    def _pixels(self, g):
        from skimage.feature import hog
        thumb = np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize((32, 32)), dtype=np.float32).ravel() / 255.0
        hist = np.histogram(g[g > 0.05], bins=32, range=(0, 1))[0].astype(np.float32)
        hist /= hist.sum() + 1e-6
        h = hog(g, orientations=8, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)
        return np.concatenate([self._n(thumb - thumb.mean()), self._n(hist * 4), self._n(h * 0.5)])

    def _deviation(self, g):
        import cv2
        mask = cv2.erode((g > 0.2).astype(np.uint8), np.ones((9, 9), np.uint8))
        if mask.sum() == 0:
            mask[:] = 1
        d = cv2.GaussianBlur((g - np.median(g[mask > 0])) * mask, (0, 0), 2)
        pos, neg = np.clip(d, 0, None), np.clip(-d, 0, None)
        tp = cv2.resize(pos, (16, 16), interpolation=cv2.INTER_AREA).ravel()
        tn = cv2.resize(neg, (16, 16), interpolation=cv2.INTER_AREA).ravel()
        hd = np.log1p(np.histogram(d[mask > 0], bins=24, range=(-0.5, 0.5))[0].astype(np.float32))
        return np.concatenate([self._n(tp), 0.6 * self._n(tn), 0.5 * self._n(hd)])

    def embed_images(self, paths):
        out = []
        for p in paths:
            g = np.asarray(Image.open(p).convert("L").resize((128, 128)), dtype=np.float32) / 255.0
            out.append(self._pixels(g) if self.kind == "pixels" else self._deviation(g))
        return l2n(out)

    def embed_texts(self, texts, query=True):
        raise NotImplementedError("classic features cannot embed text")


# ---------------------------------------------------------------- report text embedders
class TextEmbedder:
    id = "base"

    def embed(self, texts, query=False) -> np.ndarray: ...


class STTextEmbedder(TextEmbedder):
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(settings.st_model, device=settings.device)
        self.id = f"st:{settings.st_model}"

    def embed(self, texts, query=False):
        return l2n(self.model.encode(texts, normalize_embeddings=True))


class GeminiTextEmbedder(TextEmbedder):
    def __init__(self):
        self.g = GeminiEmbedder()
        self.id = f"gemini-text:{self.g.model}:{self.g.dim}"

    def embed(self, texts, query=False):
        return self.g.embed_texts(texts, query=query)


IMAGE_PROVIDERS = {"gemini": GeminiEmbedder, "medsiglip": MedSigLIPEmbedder, "biomedclip": BiomedCLIPEmbedder,
                   "clip": ClipEmbedder, "classic": ClassicEmbedder}
TEXT_PROVIDERS = {"gemini": GeminiTextEmbedder, "sentence-transformers": STTextEmbedder}


@lru_cache(maxsize=1)
def get_image_embedder() -> ImageEmbedder:
    p = settings.image_embedding_provider
    if p not in IMAGE_PROVIDERS:
        raise ValueError(f"Unknown IMAGE_EMBEDDING_PROVIDER={p}. Use one of {list(IMAGE_PROVIDERS)}")
    return IMAGE_PROVIDERS[p]()


@lru_cache(maxsize=1)
def get_text_embedder() -> TextEmbedder:
    p = settings.text_embedding_provider
    if p not in TEXT_PROVIDERS:
        raise ValueError(f"Unknown TEXT_EMBEDDING_PROVIDER={p}. Use one of {list(TEXT_PROVIDERS)}")
    return TEXT_PROVIDERS[p]()
