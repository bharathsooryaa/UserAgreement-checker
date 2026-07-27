# 🛡️ TOS Guardian — Legal AI Auditor

TOS Guardian is a local-first, autonomous consumer rights agent and Terms of Service (TOS) auditor powered by LangChain and LLMs (HuggingFace Inference API / LM Studio). It scans, parses, chunks, and semantically analyzes legalese documents, allowing you to ask natural language questions, scan for predatory clauses, grade documents across key legal risk dimensions, and compare document versions semantically.

The project is structured to run both as an interactive **Streamlit web application** and a **Model Context Protocol (MCP) server** to integrate with clients like Claude Desktop.

---

## ✨ Features

- **📥 Intelligent Document Ingestion:** Scrapes terms directly from web URLs (using Playwright + BeautifulSoup4) or processes uploaded PDF files.
- **✂️ Clause-Aware Chunker:** Custom text splitter that detects and respects structural headers (e.g., SECTION, ARTICLE, numbering patterns) to keep legal clauses coherent.
- **💾 Local-First Vector Store & RAG:** Uses a lightweight SQLite database (`tos_guardian.db`) and computes cosine similarity in-memory using NumPy over local HuggingFace embeddings (`sentence-transformers/all-MiniLM-L6-v2` by default). No external vector database or Docker containers are required.
- **🛡️ Autonomous Risk Scanning:** Scans clauses across 6 critical consumer risk dimensions:
  1. ⚖️ **Forced Arbitration:** Class actions waivers, mandatory arbitration.
  2. 👤 **Data Collection & Sharing:** Selling user data, third-party trackers, ad targeting.
  3. 💸 **Liability & Indemnity:** Safe harbors, capping damages, user-indemnifying platform.
  4. 🎨 **Intellectual Property Rights:** Broad licenses granted to the platform, ownership waivers.
  5. 🔧 **Unilateral Term Changes:** Platform changing terms at will without notice.
  6. ❌ **Account Termination:** Unilateral account bans, deletion of user content.
- **📊 Interactive Risk Scorecard:** Scores documents from 0-100 and assigns a letter grade (A-F) based on the frequency and severity of flagged red and yellow risk clauses.
- **💬 Citation-Powered QA:** Plain-English answers to user questions about agreements, citing specific clauses and showing vector similarity.
- **🔄 Semantic Document Compare (Diffing):** Directly compares two document versions, highlighting added, deleted, or modified clauses based on semantic similarity.
- **📝 Automated Audit Reports:** Generates structured legal audit reports in markdown format (Executive Summary, Scorecard, Top Dangerous Clauses, Recommendations).
- **🔌 Model Context Protocol (MCP) Support:** Exposes all agent functionality as MCP tools for LLM client integration.

---

## 🛠️ Tech Stack

- **Frontend UI:** Streamlit (customized glassmorphic styling, custom CSS, Outfit & Plus Jakarta Sans typography)
- **Agent Framework:** LangChain (AgentExecutor + Structured Tools)
- **Embeddings:** HuggingFace `sentence-transformers` (runs locally, default: `sentence-transformers/all-MiniLM-L6-v2`)
- **LLM Engine:**
  - **Google Gemini API** (via `langchain-google-genai`, e.g., `gemini-1.5-flash`)
  - **LM Studio** (via `langchain-openai` pointed to `http://localhost:1234/v1` for fully local execution)
- **Database:** SQLite + SQLAlchemy + NumPy (for local vector computation)
- **Scraping & Parsing:** Playwright, BeautifulSoup4, PyPDF

---

## 📂 Project Structure

```text
tos-guardian/
├── README.md                      # Project documentation
├── requirements.txt               # Python package dependencies
├── pyproject.toml                 # uv/pip project configuration
├── config.py                      # Global configuration and environment loaders
├── app.py                         # Streamlit web application dashboard
├── mcp_server.py                  # MCP server entry point
├── agent/
│   ├── executor.py                # LangChain AgentExecutor configuration
│   ├── tools.py                   # Custom LangChain tool definitions (Ingest, Flag, QA, Diff, etc.)
│   └── prompts.py                 # Structured legal prompt templates
├── rag/
│   ├── ingestor.py                # URL scraper & PDF parser pipeline
│   ├── chunker.py                 # Clause-aware text chunking splitter
│   └── retriever.py               # SQLite-based semantic retriever
├── db/
│   ├── connection.py              # SQLite connection and schema initializer
│   └── queries.py                 # SQLite CRUD and in-memory NumPy vector search
├── data/
│   └── dark_patterns.json         # Reference dataset of predatory legal clauses
└── tos_guardian.db                # SQLite database (auto-generated)
```

---

## 🚀 Setup Instructions

### 1. Prerequisites
- Python **>= 3.13** is recommended.
- [uv](https://github.com/astral-sh/uv) (recommended) or `pip` for dependency management.

### 2. Installation
Clone the repository and install the dependencies:

```bash
# Using uv (recommended)
uv pip install -r requirements.txt

# Or using standard pip
pip install -r requirements.txt
```

### 3. Configuration
Create a `.env` file in the root directory and configure your keys/endpoints:

```env
# HuggingFace Inference API (Primary - Free Serverless Tier)
# Get your token at https://huggingface.co/settings/tokens
HF_TOKEN=hf_your_token_here
HF_INFERENCE_MODEL=mistralai/Mistral-7B-Instruct-v0.3

# LM Studio Configuration (For offline local model execution)
LM_STUDIO_BASE_URL=http://localhost:1234/v1
LM_STUDIO_MODEL=mistral-7b-instruct

# Embedding Configuration
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_DEVICE=cpu

# Chunker Config
CHUNK_SIZE=800
CHUNK_OVERLAP=100
TOP_K_RETRIEVAL=6
```

### 4. (Optional) Playwright for JS-heavy sites
If you need to scrape JavaScript-heavy websites, install Playwright:
```bash
pip install playwright
playwright install chromium
playwright install-deps
```
The app uses `requests` + BeautifulSoup as the primary scraper and falls back to Playwright only when needed.

---

## 🖥️ Running the Application

### Option A: Streamlit Dashboard (Web Interface)
Launch the premium web UI:
```bash
streamlit run app.py
```
This opens the browser dashboard where you can:
1. Ingest a document by entering a URL or local path.
2. Run an autonomous risk scan on your terms.
3. Review categorized risk scores and exact clause text.
4. Chat directly with the agent about specific clauses.
5. Generate and download markdown audit reports.
6. Run semantic diffs between two document versions.

### Option B: Model Context Protocol (MCP) Server
Run the MCP server to connect TOS Guardian to clients like Claude Desktop:
```bash
python mcp_server.py
```

#### Configuring with Claude Desktop
Add the server to your Claude Desktop config (typically located at `~/.config/Claude/claude_desktop_config.json` on Linux/macOS or `%APPDATA%\Claude\claude_desktop_config.json` on Windows):

```json
{
  "mcpServers": {
    "tos-guardian": {
      "command": "python",
      "args": [
        "/absolute/path/to/tos-guardian/mcp_server.py"
      ],
      "env": {
        "HF_TOKEN": "hf_your_token_here"
      }
    }
  }
}
```

---

## 🛠️ MCP Tools Reference

The server exposes the following functions to your agent client:

- **`tos_ingest(source: str, title: str)`**: Ingests a web URL or local PDF. Returns the generated unique `doc_id`.
- **`tos_flag(doc_id: str)`**: Scans the clauses of the given `doc_id` and flags predatory terms.
- **`tos_score(doc_id: str)`**: Computes the overall grade (A-F), flag counts, and dimensions-level scoring.
- **`tos_query(doc_id: str, question: str)`**: Queries the document content to retrieve relevant clauses and answers questions in plain English.
- **`tos_diff(doc_id_v1: str, doc_id_v2: str)`**: Compares two versions of terms, finding deleted, added, or changed clauses.
- **`tos_report(doc_id: str)`**: Generates a comprehensive markdown report ready to read or export.

---

## 🚀 Deploy to Hugging Face Spaces

This app is ready to deploy as a **Streamlit Space** on Hugging Face.

### One-Click Deploy

1. Go to [huggingface.co/new-space](https://huggingface.co/new-space)
2. Choose **Streamlit** as the SDK
3. Set visibility to **Public**
4. Upload this repository (or connect via Git)
5. Add your **HF_TOKEN** as a Secret:
   - Go to **Settings → Secrets**
   - Name: `HF_TOKEN`
   - Value: `hf_your_token_here` (get one at https://huggingface.co/settings/tokens)
6. The Space will auto-build and deploy

### What happens automatically:
- `requirements.txt` installs all Python dependencies
- `app.py` is auto-detected as the Streamlit entry point
- The embedding model (`all-MiniLM-L6-v2`) downloads on first run (~120MB)
- HuggingFace Inference API handles all LLM calls (free serverless tier)

### Manual steps you must do on huggingface.co:
| Step | What | Where |
|------|------|-------|
| 1 | Create a Space | [huggingface.co/new-space](https://huggingface.co/new-space) |
| 2 | Choose **Streamlit** SDK | Space creation form |
| 3 | Set your `HF_TOKEN` secret | Space → Settings → Secrets |
| 4 | Push code or upload files | Space → Files tab or `git push` |

### Notes:
- The free HF Inference API has rate limits (~30 requests/min). For heavy use, consider upgrading to a PRO subscription or using Inference Endpoints.
- The SQLite database is ephemeral — data resets when the Space restarts.
- Playwright is **not included** by default to keep the image small. The app scrapes with `requests` + BeautifulSoup.

---

## ⚖️ License
This project is open-source and available under the MIT License.
