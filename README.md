# TOS Clause Fairness Classifier

A three-stage pipeline that classifies Terms of Service (TOS) clauses by fairness and generates natural-language explanations grounded in similar real-world examples.

## Architecture

```mermaid
flowchart LR
    A[TOS Clause] --> B[BERT Classifier]
    B --> C[Prediction + Confidence]
    A --> D[RAG Retriever]
    D --> E[Top-k Similar Clauses]
    C --> F[SML Explainer]
    E --> F
    F --> G[Natural-Language Explanation]
```

1. **BERT Classifier** — A fine-tuned BERT model classifies each clause into a fairness category with per-class confidence scores.
2. **RAG Retriever** — A ChromaDB-backed retriever fetches the top-k most similar labeled clauses from a curated pool.
3. **SML Explainer** — A small language model (via LM Studio) generates a grounded explanation using the BERT output and RAG examples.

## Quick Start

### Prerequisites

- Python 3.11+
- [LM Studio](https://lmstudio.ai/) running locally with a model loaded (for explanations)

### Installation

```bash
git clone https://github.com/bharathsooryaa/UserAgreement-checker.git
cd UserAgreement-checker

# Using uv (recommended)
uv sync

# Or using pip
pip install -r requirements.txt
```

### Configuration

Copy the example environment file and edit as needed:

```bash
cp .env.example .env
```

Key settings in `.env`:

| Variable | Default | Description |
|---|---|---|
| `LMSTUDIO_BASE_URL` | `http://localhost:1234/v1` | LM Studio API endpoint |
| `LMSTUDIO_MODEL` | `qwen/qwen3-1.7b` | Model loaded in LM Studio |
| `BERT_MODEL_PATH` | `bsooryaa/Bertclass` | HF Hub repo or local path to BERT model |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformers model for embeddings |
| `DEFAULT_K` | `5` | Number of RAG examples to retrieve |

## Usage

### Interactive CLI

```bash
python run.py
```

Paste a TOS clause at the prompt and get the classification, confidence scores, and explanation.

### One-shot classification

```bash
python run.py --clause "You agree to binding arbitration..."
python run.py --clause "..." --k 3                # override RAG example count
python run.py --clause "..." --no-explanation      # BERT-only, skip SML
```

### Web UI (Gradio)

```bash
python ui.py                  # opens at http://127.0.0.1:7860
python ui.py --share          # public shareable link
```

## Project Structure

```
├── agent/                     # Core ML pipeline
│   ├── bert_classifier.py     # BERT inference (classification)
│   ├── classifier.py          # LLM-based classifier (legacy/fallback)
│   ├── explainer.py           # SML explanation generator
│   ├── prompts.py             # Prompt templates for SML
│   ├── train_bert.py          # BERT fine-tuning script
│   └── eval.py                # Evaluation utilities
├── rag/                       # Retrieval-Augmented Generation
│   ├── retriever.py           # ChromaDB similarity search
│   └── store.py               # Vector store ingestion
├── data/                      # Dataset files
│   ├── rag_pool.jsonl         # Labeled clauses for RAG
│   └── eval.jsonl             # Evaluation set
├── chroma_db/                 # Persisted ChromaDB collection
├── models/                    # Local model checkpoints
├── notebooks/                 # Jupyter notebooks
├── config.py                  # Central configuration
├── run.py                     # CLI entry point
├── ui.py                      # Gradio web UI
└── pyproject.toml             # Project metadata and dependencies
```

## Training

To fine-tune the BERT model on the CodeHima TOS dataset:

```bash
python agent/train_bert.py
```

Or use the Jupyter notebook: `train_bert_CodeHima_TOS_Dataset.ipynb`

## Evaluation

```bash
python agent/eval.py
```

Generates evaluation metrics and a benchmark report in `results/`.

## License

MIT
