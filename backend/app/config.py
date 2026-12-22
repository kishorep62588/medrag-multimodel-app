"""All settings come from environment variables / backend/.env (see .env.example)."""
import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BACKEND_DIR / ".env")


def _bool(name, default):
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


class Settings:
    def __init__(self):
        # --- answer writing (vision-language model) ---
        self.llm_provider = os.getenv("LLM_PROVIDER", "gemini").lower()          # gemini | ollama | extractive
        self.google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or ""
        self.gemini_chat_model = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.8-flash")
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "gemma3:4b")              # any vision model you have pulled
        self.describe_query_image = _bool("DESCRIBE_QUERY_IMAGE", True)          # caption an uploaded image to also search reports

        # --- embeddings ---
        # image index: gemini | medsiglip | biomedclip | clip | classic
        self.image_embedding_provider = os.getenv("IMAGE_EMBEDDING_PROVIDER", "gemini").lower()
        # report (text) index: gemini | sentence-transformers
        self.text_embedding_provider = os.getenv("TEXT_EMBEDDING_PROVIDER", "gemini").lower()
        self.gemini_embedding_model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
        self.gemini_embedding_dim = int(os.getenv("GEMINI_EMBEDDING_DIM", "768"))
        self.medsiglip_model = os.getenv("MEDSIGLIP_MODEL", "google/medsiglip-448")
        self.biomedclip_model = os.getenv("BIOMEDCLIP_MODEL", "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
        self.clip_model = os.getenv("CLIP_MODEL", "clip-ViT-B-32")
        self.st_model = os.getenv("ST_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        self.device = os.getenv("DEVICE", "cpu")

        # --- retrieval ---
        self.top_k = int(os.getenv("TOP_K", "5"))
        self.rrf_k = int(os.getenv("RRF_K", "60"))
        self.min_image_score = float(os.getenv("MIN_IMAGE_SCORE", "0.0"))
        self.min_text_score = float(os.getenv("MIN_TEXT_SCORE", "0.15"))
        self.send_images_to_llm = _bool("SEND_IMAGES_TO_LLM", True)
        self.max_llm_images = int(os.getenv("MAX_LLM_IMAGES", "4"))

        # --- storage / server ---
        self.data_dir = Path(os.getenv("DATA_DIR", BACKEND_DIR / "data")).resolve()
        self.max_upload_mb = int(os.getenv("MAX_UPLOAD_MB", "25"))
        self.cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:8501").split(",") if o.strip()]

    # derived paths
    @property
    def images_dir(self):
        return self.data_dir / "images"

    @property
    def queries_dir(self):
        return self.data_dir / "queries"

    @property
    def index_dir(self):
        return self.data_dir / "index"

    @property
    def db_url(self):
        return f"sqlite:///{self.data_dir / 'medrag.db'}"

    def ensure_dirs(self):
        for d in (self.data_dir, self.images_dir, self.queries_dir, self.index_dir):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()

ALLOWED_IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".dcm"}
DIAGNOSES = ["Glioma", "Meningioma", "Pituitary adenoma", "No tumor", "Other"]
SEQUENCES = ["T1", "T1c", "T2", "FLAIR", "DWI", "CT", "Other"]
