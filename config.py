import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Workspace Root
BASE_DIR = Path(__file__).resolve().parent

# Database Config
DB_PATH = BASE_DIR / "tos_guardian.db"
POSTGRES_URL = f"sqlite:///{DB_PATH}"

# Seed Data Path
DARK_PATTERNS_JSON = BASE_DIR / "data" / "dark_patterns.json"

# Embedding Model Config
# Uses HuggingFace Inference API (no local torch/model download needed)
# Free tier supports sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# LLM Configurations
# HuggingFace Inference API (Primary - Free Serverless Tier)
# Get your token from https://huggingface.co/settings/tokens
HF_TOKEN = os.getenv("HF_TOKEN", "")
HF_INFERENCE_MODEL = os.getenv("HF_INFERENCE_MODEL", "mistralai/Mistral-7B-Instruct-v0.3")

# LM Studio (Secondary / Fallback - Local API)
LM_STUDIO_BASE_URL = os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1")
LM_STUDIO_MODEL = os.getenv("LM_STUDIO_MODEL", "mistral-7b-instruct")

# Chunking Config
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
TOP_K_RETRIEVAL = int(os.getenv("TOP_K_RETRIEVAL", "6"))

# HuggingFace Datasets Cache — store TOS_Dataset in project's data/ folder
os.environ["HF_DATASETS_CACHE"] = str(BASE_DIR / "data" / "datasets_cache")

# Risk Weights for Scoring
RISK_WEIGHTS = {
    "red": 10,
    "yellow": 4,
    "green": 0,
    "unclassified": 0
}
