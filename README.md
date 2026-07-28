---
title: TOS Guardian
emoji: 🛡️
colorFrom: indigo
colorTo: purple
sdk: streamlit
python_version: "3.13"
app_file: app.py
pinned: false
---

# 🛡️ TOS Guardian — Legal AI Auditor & Consumer Advocate

TOS Guardian is an autonomous AI-powered Terms of Service (TOS) auditor and consumer rights agent. Built on **LangChain** and featuring both an interactive **Streamlit dashboard** and a **Model Context Protocol (MCP) server**, it scans long, complex legal agreements, flags predatory clauses, calculates risk scorecards, and provides semantic diff comparisons between document versions.

The system is designed to run locally and cost-effectively, combining local sentence-transformers for offline text embeddings, SQLite for document and clause storage, and the Google Gemini API (or a local LM Studio fallback) for legal classification and report generation.

---

## 🚀 Key Features

* **📥 Structure-Aware Ingestion:** Scrapes websites (using BeautifulSoup with Playwright fallback for JS-heavy pages) or parses local PDF files. Documents are split into individual clauses using a custom, structure-aware parser.
* **🛡️ Autonomous Risk Scanning:** Scans clauses across 6 major consumer risk dimensions and flags concerns as **Red Flags** (high risk), **Yellow Flags** (moderate risk), or **Green** (standard/safe).
* **📊 Graded Risk Scorecard:** Generates a comprehensive risk grade (from **A** to **F**) and numeric scores for 6 legal dimensions:
  1. *Forced Arbitration* (Class action waivers, AAA/JAMS rules)
  2. *Data Collection & Sharing* (Selling user data, advertising trackers)
  3. *Liability & Indemnity* (Extremes of disclaimer, capped damages)
  4. *Intellectual Property Rights* (Broad perpetual content licenses)
  5. *Unilateral Term Changes* (Changes without notification)
  6. *Account Termination* (Sudden deletion without cause or refund)
* **💬 Natural Language QA:** Chat directly with your agreements. The agent retrieves relevant clauses via semantic search and drafts plain-English answers with citations.
* **🔄 Semantic Version Diffing:** Compare two versions of a document (e.g., a service's 2024 terms vs. its 2026 update) using vector embeddings to identify newly added, deleted, or modified clauses.
* **📝 Legal Audit Reports:** Generate and download structured, plain-English legal audit reports summarizing findings, risk scorecards, and recommendations.

---

## 🛠️ Technical Architecture

```
                                  [ Streamlit UI ]   <-->  [ Local Web Client ]
                                         ^
                                         |
                                         v
 [ Web URL / PDF ]  --> [ Ingestor ] --> [ SQLite Database ] <--> [ NumPy Cosine Sim ]
                              |             (Documents & Chunks)
                              v
                   [ Clause-Aware Chunker ]
                              |
                              v
                 [ HuggingFace Embeddings ]
                  (all-MiniLM-L6-v2 / local)
```

### Chunker & Database Schema
Documents are processed by a `ClauseAwareSplitter` that targets legal headers (e.g., `1.`, `SECTION`, `ARTICLE`, `LIMITATION`) and double newlines. 
Chunks are stored in a local SQLite database (`tos_guardian.db`):
* **`tos_documents`**: Stores document IDs, source URLs, titles, and ingestion dates.
* **`tos_clauses`**: Stores text, clause indices, classified risk levels, reasons, user-friendly impact descriptions, metadata, and high-dimensional vector embeddings (stored as BLOBs).

### Embeddings & Vector Operations
* **Embeddings:** HuggingFace `sentence-transformers/all-MiniLM-L6-v2` runs locally via PyTorch, mapping text clauses to 384-dimensional dense vectors.
* **Semantic Retrieval & Diffing:** Done using standard cosine similarity calculations (facilitated by NumPy array multiplication) to identify modified clauses and match user questions.

---

## 📦 Tech Stack

* **Orchestration:** LangChain (AgentExecutor, StructuredTool, PromptTemplates)
* **LLM Engine:** Google Gemini API (Primary) / Local OpenAI-compatible API (LM Studio fallback)
* **Local Embeddings:** HuggingFace Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`) via PyTorch
* **Data Storage:** SQLite with SQLAlchemy ORM
* **Frontend:** Streamlit
* **MCP Integration:** Model Context Protocol (stdio transport)
* **Scraping & Parsing:** Playwright, BeautifulSoup4, PyPDF

---

## ⚙️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/bharathsooryaa/UserAgreement-checker.git
cd UserAgreement-checker
```

### 2. Set Up Virtual Environment
Use `uv` (recommended) or standard `venv`:
```bash
# Using uv
uv venv
source .venv/bin/activate

# Or using standard python
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```
To install browser binaries required for Playwright:
```bash
playwright install chromium
```

### 4. Configure Environment Variables
Create a `.env` file in the root directory:
```ini
# --- Primary LLM Configuration ---
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-1.5-flash

# --- Local Fallback Configuration (Optional) ---
LM_STUDIO_BASE_URL=http://localhost:1234/v1
LM_STUDIO_MODEL=mistral-7b-instruct

# --- Embeddings Config ---
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_DEVICE=cpu

# --- Ingestion Config ---
CHUNK_SIZE=800
CHUNK_OVERLAP=100
TOP_K_RETRIEVAL=6
```

---

## 🖥️ Running the Application

### 1. Launch the Streamlit Dashboard
Start the interactive dashboard to upload files, scan documents, compare versions, and chat with agreements:
```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

### 2. Run the MCP Server
TOS Guardian can run as a Model Context Protocol (MCP) server, exposing its auditing tools directly to LLM clients (like Claude Desktop).

To start the server manually via stdio:
```bash
python3 mcp_server.py
```

#### Claude Desktop Integration
Add the following configuration to your `claude_desktop_config.json` (typically located in `~/.config/Claude/claude_desktop_config.json` on Linux/macOS, or `%APPDATA%\Claude\claude_desktop_config.json` on Windows):

```json
{
  "mcpServers": {
    "tos-guardian": {
      "command": "python3",
      "args": [
        "/absolute/path/to/UserAgreement-checker/mcp_server.py"
      ],
      "env": {
        "GEMINI_API_KEY": "your_gemini_api_key_here",
        "GEMINI_MODEL": "gemini-1.5-flash"
      }
    }
  }
}
```

#### Registered MCP Tools:
* `tos_ingest`: Ingests a document from a Web URL or PDF path.
* `tos_query`: Scopes a plain-English question to a specific document.
* `tos_flag`: Scans and flags risky/predatory terms.
* `tos_score`: Computes graded score breakdowns.
* `tos_diff`: Semantically compares two document versions.
* `tos_report`: Generates a full legal audit report.

---

## 🧪 Running Tests & Verification

Verify the system configurations, LLM connectivity, database migrations, and RAG search functionality:

```bash
# Verify Google Gemini / LLM connectivity
python3 tests/test_gemini.py

# Verify Database initialization, Ingestion, and Semantic Search
python3 tests/test_rag.py

# Verify Agent Executor configuration and tool outputs
python3 tests/test_agent.py

# Run RAG-as-few-shot benchmark (zero-shot vs RAG-few-shot comparison)
python3 tests/benchmark_rag_fewshot.py --k 3 --limit 0
```

---

## 📊 Benchmarks

Risk classification evaluated on the [CodeHima/TOS_Dataset](https://huggingface.co/datasets/CodeHima/TOS_Dataset) using a stratified 70-15-15 train/val/test split (6,831 total clauses).

### RAG-as-Few-Shot Approach

Instead of static examples, we retrieve the top-k most semantically similar labeled clauses from the training set using `sentence-transformers/all-MiniLM-L6-v2` embeddings and inject them as dynamic few-shot examples in the prompt.

```
Test Clause → embed → cosine similarity vs 4,781 train embeddings → top-k → prompt → LLM
```

### Results: `google/gemma-4-e4b` (via LM Studio)

> Run `python3 tests/benchmark_rag_fewshot.py --k 3 --limit 0` for full results (1,025 test samples).
> Use `--limit N` for a quick balanced subset. Set `--skip-zero-shot` to run only RAG-few-shot.

| Strategy | Accuracy | Green F1 | Yellow F1 | Red F1 |
|----------|----------|----------|-----------|--------|
| Zero-Shot | _(run benchmark)_ | - | - | - |
| RAG-Few-Shot (k=3) | _(run benchmark)_ | - | - | - |

> **Note**: Full benchmark takes ~12 hours on a 4B model at ~40s/inference. Use `--limit 30` for a quick smoke test (~40 min).

---

## 📂 Repository Structure

```
UserAgreement-checker/
├── app.py                  # Streamlit dashboard entry point
├── mcp_server.py           # Model Context Protocol server
├── config.py               # Shared app configuration and environment loading
├── requirements.txt        # PIP dependencies
├── pyproject.toml          # Project package definitions
├── agent/                  # Legal Agent Logic
│   ├── executor.py         # LangChain AgentExecutor instantiation
│   ├── prompts.py          # Structured risk and report prompt templates
│   └── tools.py            # LangChain StructuredTools implementation
├── db/                     # Data Access Layer
│   ├── connection.py       # SQLite connection and automatic table creation
│   └── queries.py          # CRUD query definitions for documents and clauses
├── rag/                    # Retrieval-Augmented Generation Layer
│   ├── chunker.py          # Legal heading character splitter
│   ├── ingestor.py         # Scraper, parser, and batch embedding writer
│   └── retriever.py        # Cosine similarity document retriever
├── models/                 # Validation schemas
│   └── schemas.py          # Pydantic schemas for structured LLM input/output
├── data/                   # Seed Assets
│   └── dark_patterns.json  # Reference corpus for legal risk classification
└── tests/                  # Verification scripts
    ├── test_agent.py       # Verifies LangChain Agent tools
    ├── test_gemini.py      # Tests connection to Gemini API
    ├── test_rag.py         # Tests ingestion and vector similarity retrieval
    ├── evaluate_pipeline.py  # Metrics utilities + golden dataset eval
    └── benchmark_rag_fewshot.py  # RAG-as-few-shot benchmark (70-15-15 split)
```
