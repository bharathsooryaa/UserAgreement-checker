"""Central configuration for the TOS clause fairness classifier.

Every tunable knob lives in ``.env`` (see the file for documentation).
This module loads ``.env`` via python-dotenv and exposes all settings with
sensible defaults so nothing breaks if ``.env`` is missing or incomplete.

Derived paths (data dirs, Chroma path, etc.) are computed here — they are
not in ``.env`` because they're workspace-relative.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the project root (same directory as this file).
# Does NOT override existing env vars — .env is a fallback.
_ENV_PATH = Path(__file__).parent / ".env"
load_dotenv(_ENV_PATH, override=False)


def _env(key: str, default: str) -> str:
    return os.getenv(key, default)


def _env_int(key: str, default: int) -> int:
    val = os.getenv(key)
    return int(val) if val is not None else default


def _env_float(key: str, default: float) -> float:
    val = os.getenv(key)
    return float(val) if val is not None else default


# --- LM Studio / LLM settings -----------------------------------------
LMSTUDIO_BASE_URL = _env("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
LMSTUDIO_API_KEY = _env("LMSTUDIO_API_KEY", "lm-studio")
LMSTUDIO_MODEL = _env("LMSTUDIO_MODEL", "qwen/qwen3-1.7b")
LLM_TEMPERATURE = _env_float("LLM_TEMPERATURE", 0.0)
LLM_MAX_TOKENS = _env_int("LLM_MAX_TOKENS", 512)
LLM_REQUEST_TIMEOUT = _env_int("LLM_REQUEST_TIMEOUT", 60)

# --- Embeddings / vector store -----------------------------------------
EMBEDDING_MODEL = _env("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHROMA_PATH = str(Path(__file__).parent / "chroma_db")
COLLECTION_NAME = _env("COLLECTION_NAME", "tos_clauses")
DEFAULT_K = _env_int("DEFAULT_K", 5)

# --- Labels ------------------------------------------------------------
LABELS = ["clearly_fair", "potentially_unfair", "clearly_unfair"]

# --- Data paths --------------------------------------------------------
DATA_DIR = Path(__file__).parent / "data"
RAG_POOL_PATH = DATA_DIR / "rag_pool.jsonl"
EVAL_PATH = DATA_DIR / "eval.jsonl"
DATASET_STATS_PATH = DATA_DIR / "dataset_stats.json"

HF_DATASET_NAME = "CodeHima/TOS_Dataset"

# --- Results -----------------------------------------------------------
RESULTS_DIR = Path(__file__).parent / "results"
RAW_PREDICTIONS_PATH = RESULTS_DIR / "raw_predictions.jsonl"
BENCHMARK_REPORT_PATH = RESULTS_DIR / "benchmark_report.json"
BERT_PREDICTIONS_PATH = RESULTS_DIR / "bert_predictions.jsonl"
BERT_BENCHMARK_REPORT_PATH = RESULTS_DIR / "bert_benchmark_report.json"

# --- BERT fine-tuned classifier -----------------------------------------
BERT_MODEL_NAME = _env("BERT_MODEL_NAME", "bert-base-uncased")
# Set BERT_MODEL_PATH to a Hugging Face Hub repo ID (e.g. "bsooryaa/Bertclass")
# or a local path (e.g. "models/bert_tos").  Hub IDs are downloaded on first use.
BERT_MODEL_PATH = _env("BERT_MODEL_PATH", "bsooryaa/Bertclass")
BERT_MAX_LENGTH = _env_int("BERT_MAX_LENGTH", 256)
BERT_BATCH_SIZE = _env_int("BERT_BATCH_SIZE", 16)
BERT_EPOCHS = _env_int("BERT_EPOCHS", 5)
BERT_LEARNING_RATE = _env_float("BERT_LEARNING_RATE", 2e-5)
BERT_DEVICE = _env("BERT_DEVICE", "cpu")  # "cpu" or "cuda"

# --- SML Explanation generator ------------------------------------------
EXPLANATION_TEMPERATURE = _env_float("EXPLANATION_TEMPERATURE", 0.3)
EXPLANATION_MAX_TOKENS = _env_int("EXPLANATION_MAX_TOKENS", 512)
EXPLANATION_K = _env_int("EXPLANATION_K", 5)  # RAG examples for explanation

# --- Evaluation --------------------------------------------------------
DEFAULT_EVAL_N = _env("DEFAULT_EVAL_N", "50")  # str so "all" is valid
DEFAULT_SEED = _env_int("DEFAULT_SEED", 42)
EVAL_MAX_CONCURRENCY = _env_int("EVAL_MAX_CONCURRENCY", 4)
