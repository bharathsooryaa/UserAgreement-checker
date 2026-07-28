"""Central configuration for the TOS clause fairness classifier.

Every tunable knob for the project lives here so experiments (embedding
model, k, LM Studio model id, etc.) can be changed in one place.
"""

from pathlib import Path

# --- LM Studio / LLM settings -----------------------------------------
# LM Studio exposes an OpenAI-compatible server. The API key is unused by
# LM Studio but the OpenAI client requires a non-empty string.
LMSTUDIO_BASE_URL = "http://localhost:1234/v1"
LMSTUDIO_API_KEY = "lm-studio"
LMSTUDIO_MODEL = "qwen/qwen3-1.7b"
LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 512
LLM_REQUEST_TIMEOUT = 60  # seconds

# --- Embeddings / vector store -----------------------------------------
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHROMA_PATH = str(Path(__file__).parent / "chroma_db")
COLLECTION_NAME = "tos_clauses"
DEFAULT_K = 5

# --- Labels --------------------------------------------------------------
LABELS = ["clearly_fair", "potentially_unfair", "clearly_unfair"]

# --- Data paths ----------------------------------------------------------
DATA_DIR = Path(__file__).parent / "data"
RAG_POOL_PATH = DATA_DIR / "rag_pool.jsonl"
EVAL_PATH = DATA_DIR / "eval.jsonl"
DATASET_STATS_PATH = DATA_DIR / "dataset_stats.json"

HF_DATASET_NAME = "CodeHima/TOS_Dataset"

# --- Results ---------------------------------------------------------------
RESULTS_DIR = Path(__file__).parent / "results"
RAW_PREDICTIONS_PATH = RESULTS_DIR / "raw_predictions.jsonl"
BENCHMARK_REPORT_PATH = RESULTS_DIR / "benchmark_report.json"

DEFAULT_EVAL_N = 50
DEFAULT_SEED = 42
