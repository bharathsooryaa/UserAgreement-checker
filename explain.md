# 🛡️ TOS Guardian — Comprehensive Project Explanation

> **A LangChain-powered autonomous Terms of Service auditor for consumer rights advocacy**
>
> Designed for interview walkthroughs: architecture, code, decisions, and trade-offs.

---

## Table of Contents

1. [Problem Statement & Motivation](#1-problem-statement--motivation)
2. [High-Level System Architecture](#2-high-level-system-architecture)
3. [Project Structure](#3-project-structure)
4. [Component Deep Dives](#4-component-deep-dives)
   - [4.1 Ingestion Pipeline (`rag/`)](#41-ingestion-pipeline-rag)
   - [4.2 Database Layer (`db/`)](#42-database-layer-db)
   - [4.3 LLM & Tool Layer (`agent/`)](#43-llm--tool-layer-agent)
   - [4.4 LangChain Agent Executor](#44-langchain-agent-executor)
   - [4.5 Streamlit Frontend (`app.py`)](#45-streamlit-frontend-apppy)
   - [4.6 MCP Server (`mcp_server.py`)](#46-mcp-server-mcpserverpy)
5. [Key Design Decisions & Trade-offs](#5-key-design-decisions--trade-offs)
6. [Data Flow Walkthrough](#6-data-flow-walkthrough)
7. [Scoring & Risk Model](#7-scoring--risk-model)
8. [Deployment Strategy](#8-deployment-strategy)
9. [Testing & Evaluation](#9-testing--evaluation)
10. [Future Roadmap](#10-future-roadmap)

---

## 1. Problem Statement & Motivation

### The Problem

Terms of Service (TOS) agreements are **intentionally long, dense, and opaque**. The average person:

- Never reads them (studies show <1% of users read TOS)
- Can't understand legal jargon even if they try
- Has no tool to quickly answer: *"Is this agreement predatory?"*

### The Solution

**TOS Guardian** is an autonomous AI agent that:

1. **Ingests** TOS documents from URLs or PDFs
2. **Structurally chunks** them into legal clauses using regex-aware splitting
3. **Classifies risk** across 6 consumer-harm dimensions (Red/Yellow/Green)
4. **Answers plain-English questions** via semantic search + LLM
5. **Diffs two versions** to surface what changed
6. **Generates audit reports** in consumer-friendly language

---

## 2. High-Level System Architecture

```mermaid
flowchart TB
    subgraph Input["📥 Input Layer"]
        URL["🌐 Web URL"]
        PDF["📄 PDF File"]
    end

    subgraph Ingestion["🔧 Ingestion Pipeline"]
        Scraper["BeautifulSoup + Playwright Fallback"]
        Parser["PyPDF Parser"]
        Chunker["ClauseAwareSplitter\n(Regex + RecursiveCharSplitter)"]
        Embedder["HuggingFace Inference API\n(all-MiniLM-L6-v2 → 384-dim)"]
    end

    subgraph Storage["🗄️ Storage Layer"]
        SQLite[("SQLite DB\n(tos_guardian.db)")]
        Docs["tos_documents\n(metadata)"]
        Clauses["tos_clauses\n(text + 384-dim BLOB embeddings)"]
    end

    subgraph Agent["🤖 Agent Layer"]
        LLM["LLM Factory\n(HuggingFace Inference / LM Studio)"]
        Tools["6 LangChain StructuredTools"]
        Executor["LangChain Agent Executor\n(create_agent)"]
    end

    subgraph UI["🖥️ Interface Layer"]
        Streamlit["Streamlit Dashboard\n(5 tabs)"]
        MCP["MCP Server\n(stdio transport)"]
    end

    URL --> Scraper
    PDF --> Parser
    Scraper --> Chunker
    Parser --> Chunker
    Chunker --> Embedder
    Embedder --> Clauses
    Docs --> SQLite
    Clauses --> SQLite

    SQLite <--> Tools
    LLM <--> Tools
    Tools --> Executor

    Executor <--> Streamlit
    Executor <--> MCP

    style Streamlit fill:#6366f1,color:#fff
    style MCP fill:#6366f1,color:#fff
    style SQLite fill:#10b981,color:#fff
    style LLM fill:#f59e0b,color:#000
```

### Architectural Layers

| Layer | Responsibility | Technology |
|-------|---------------|------------|
| **Input** | Accept URLs or PDFs | BeautifulSoup4, Playwright, PyPDF |
| **Ingestion** | Extract, chunk, embed, classify | Custom `ClauseAwareSplitter`, HF Inference API |
| **Storage** | Persist documents + vector embeddings | SQLite (raw, no extension needed) |
| **Agent** | LLM orchestration + 6 tools | LangChain, HuggingFace/Mistral |
| **Interface** | User-facing dashboard + API | Streamlit, MCP stdio |

---

## 3. Project Structure

```
TOS check agent/
├── app.py                  # Streamlit UI (5-tab dashboard)
├── main.py                 # Entry point stub
├── config.py               # Centralized config + env loading
├── mcp_server.py           # Model Context Protocol server
├── pyproject.toml          # Project dependencies (uv/pip)
├── requirements.txt        # Pip dependencies
├── implementation_plan2.md # HuggingFace Spaces deployment plan
│
├── agent/                  # 🤖 Agent & Tool layer
│   ├── executor.py         # LangChain agent factory
│   ├── prompts.py          # LLM prompt templates (3 prompts)
│   └── tools.py            # 6 tool implementations + LLM factory
│
├── rag/                    # 🔍 Retrieval-Augmented Generation
│   ├── chunker.py          # ClauseAwareSplitter (regex-based)
│   ├── ingestor.py         # TOSIngestor (scrape/parse → embed → store)
│   └── retriever.py        # TOSRetriever (custom LangChain retriever)
│
├── db/                     # 🗄️ Database layer
│   ├── connection.py       # SQLite connection + schema init
│   └── queries.py          # CRUD + semantic_search()
│
├── models/                 # 📐 Pydantic schemas
│   └── schemas.py          # Input/output validation models
│
├── data/                   # 📦 Seed data
│   └── dark_patterns.json  # 6 known dark patterns with indicators
│
└── tests/                  # 🧪 Test suite
    ├── test_agent.py       # Agent connectivity verification
    ├── test_gemini.py      # Gemini API test
    ├── test_rag.py         # RAG pipeline test
    ├── evaluate_pipeline.py # Golden dataset evaluation
    └── benchmark_tos_dataset.py
```

---

## 4. Component Deep Dives

### 4.1 Ingestion Pipeline (`rag/`)

#### 4.1.1 Dual-Mode Scraping (`ingestor.py`)

```python
class TOSIngestor:
    def scrape_url(self, url: str) -> str:
        # Strategy 1: Fast. requests + BeautifulSoup (works for 90% of sites)
        response = requests.get(url, headers=headers, timeout=15)
        soup = BeautifulSoup(response.text, "lxml")
        for s in soup(["script", "style", "nav", "footer", "header", "aside"]):
            s.decompose()  # Strip boilerplate

        # Strategy 2: Fallback. Playwright for JS-heavy SPAs
        # Triggered only if Strategy 1 returns <200 chars
        from playwright.sync_api import sync_playwright
        browser = p.chromium.launch(headless=True)
        page.goto(url, wait_until="networkidle", timeout=30000)
```

**Decision**: Two-tier scraping. `requests` is fast for static legal pages; Playwright is a heavy but necessary fallback for React-rendered TOS pages.

#### 4.1.2 Clause-Aware Chunking (`chunker.py`)

This is the **most architecturally significant component**. Legal documents have natural structural boundaries that generic text splitters miss.

```python
class ClauseAwareSplitter:
    def __init__(self, chunk_size=800, chunk_overlap=100):
        # Hierarchical separators: sections → subsections → paragraphs
        self.separators = [
            r"\n\s*(?=(?:Section|SECTION|Article|ARTICLE)\s+\d+)",   # "Section 1"
            r"\n\s*(?=\d+\.\d+\s+[A-Z])",                             # "2.1 Overview"
            r"\n\s*(?=\d+\.\s+[A-Z])",                                 # "3. Terms"
            r"\n\s*(?=[A-Z\s]{10,}\n)",                                # ALL CAPS headings
            "\n\n", "\n", " "
        ]
```

**Category Classification by Keyword Scoring**:

```python
def _classify_chunk(self, text: str) -> str:
    # 6 risk categories with weighted keyword lists
    self.category_keywords = {
        "arbitration": ["arbitration", "class action", "waive", "dispute resolution", ...],
        "data_sharing": ["collect", "share", "sell", "third party", "cookies", ...],
        "liability": ["indemnify", "limitation of liability", "as is", "warranty", ...],
        "ip_ownership": ["license", "royalty-free", "perpetual", "irrevocable", ...],
        "unilateral_changes": ["change at any time", "sole discretion", "modify", ...],
        "termination": ["terminate", "suspend", "without notice", "disable", ...]
    }
    # Count keyword occurrences; highest score wins
    scores = {cat: sum(text_lower.count(kw) for kw in kws) for cat, kws in ...}
    return max(scores, key=scores.get) or "general"
```

**Why this matters**: Instead of naively splitting every N characters, this preserves legal semantics. You can't evaluate "arbitration risk" if the arbitration clause is split across 3 chunks.

#### 4.1.3 Embedding Strategy

```python
# Uses HuggingFace Inference API — NO local model download needed
self.embeddings = HuggingFaceInferenceAPIEmbeddings(
    api_key=HF_TOKEN,
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Batch embedding in groups of 32 for API efficiency
for i in range(0, len(docs), 32):
    batch = docs[i : i + 32]
    embeddings = self.embeddings.embed_documents([d.page_content for d in batch])
```

**Decision**: `all-MiniLM-L6-v2` (384-dim) over larger models. It's fast on CPU (<100ms per embedding), produces quality enough vectors for legal text similarity, and the 384-dim BLOBs keep SQLite storage compact.

---

### 4.2 Database Layer (`db/`)

#### Schema Design

```sql
CREATE TABLE tos_documents (
    doc_id TEXT PRIMARY KEY,           -- SHA256(source + timestamp)[:16]
    source_url TEXT,
    title TEXT,
    ingest_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE tos_clauses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT,                       -- FK → tos_documents
    clause_index INTEGER,              -- Order in original document
    clause_text TEXT,                  -- The legal text
    clause_type TEXT,                  -- arbitration|data_sharing|liability|...
    risk_level TEXT DEFAULT 'unclassified',  -- red|yellow|green|unclassified
    risk_reason TEXT,                  -- LLM-generated legal reasoning
    user_impact TEXT,                  -- Plain-English impact explanation
    embedding BLOB,                    -- np.float32.tobytes() of 384-dim vector
    metadata TEXT,                     -- JSON blob
    FOREIGN KEY(doc_id) REFERENCES tos_documents(doc_id) ON DELETE CASCADE
);
```

#### Semantic Search with NumPy (`queries.py`)

**Key decision: No vector database.** Cosine similarity is computed in-memory with NumPy:

```python
def semantic_search(doc_id, query_embedding, limit=6, clause_type=None):
    # Load ALL clauses for this document (typically 20–100 clauses)
    rows = conn.execute("SELECT ... FROM tos_clauses WHERE doc_id = ?", (doc_id,))

    q_vec = np.array(query_embedding, dtype=np.float32)
    q_norm = np.linalg.norm(q_vec)

    results = []
    for row in rows:
        c_vec = np.frombuffer(row["embedding"], dtype=np.float32)
        similarity = float(np.dot(q_vec, c_vec) / (q_norm * np.linalg.norm(c_vec)))
        results.append({...})

    results.sort(key=lambda x: x["similarity"], reverse=True)
    return results[:limit]
```

| Approach | Why Chosen | Trade-off |
|----------|-----------|-----------|
| **SQLite + NumPy** | Zero infra, no Docker, portable | Not suitable for >100K documents |
| ~~ChromaDB~~ | Would need separate service | Overkill for single-user TOS audit |
| ~~Pinecone~~ | Managed, scalable | Cloud dependency, cost, network latency |

**The math**: For a typical TOS (50–100 clauses × 384-dim vectors), cosine similarity on the entire set runs in <5ms. No index needed.

---

### 4.3 LLM & Tool Layer (`agent/`)

#### 4.3.1 LLM Factory with Fallback (`tools.py`)

```python
def get_llm():
    # PRIMARY: HuggingFace Inference API (free serverless tier)
    if HF_TOKEN:
        return HuggingFaceEndpoint(
            repo_id="mistralai/Mistral-7B-Instruct-v0.3",
            huggingfacehub_api_token=HF_TOKEN,
            temperature=0.1,     # Low temp = deterministic legal analysis
            max_new_tokens=512,
        )

    # FALLBACK: Local LM Studio (OpenAI-compatible API)
    return ChatOpenAI(
        base_url="http://localhost:1234/v1",
        api_key="lm-studio",
        model="mistral-7b-instruct",
        temperature=0.1
    )
```

**Connection caching**: A module-level `_HF_CACHE` dict avoids re-testing the HF connection on every tool call:

```python
_HF_CACHE = {"token": None, "model": None, "available": None}
# Only re-validates if token/model changed
```

#### 4.3.2 The 6 Tools

| Tool | Function | Input | Output |
|------|----------|-------|--------|
| `tos_ingest` | Scrape/parse → chunk → embed → store | URL or PDF path | `doc_id`, status |
| `tos_flag` | LLM-classify each clause as red/yellow/green | `doc_id` | Count of scanned/flagged |
| `tos_score` | Compute risk scorecard (A–F grade) | `doc_id` | Grade, 6-dimension scores |
| `tos_query` | Semantic search + LLM plain-English answer | `doc_id`, question | Answer with clause citations |
| `tos_diff` | Embedding cosine-similarity comparison | `doc_id_v1`, `doc_id_v2` | Added/modified/deleted/unchanged |
| `tos_report` | Full LLM-generated audit report | `doc_id` | Markdown report |

#### 4.3.3 Prompt Engineering (`prompts.py`)

Three carefully crafted prompts drive the system:

**CLAUSE_RISK_PROMPT** (for `tos_flag`):
- Constrained JSON-only output: `{risk_level, reason, user_impact}`
- Includes seed dark patterns as few-shot context
- Temperature = 0.1 to avoid hallucinated risk levels

**PLAIN_ENGLISH_QA_PROMPT** (for `tos_query`):
- Forces citation of clause numbers
- Explicitly tells the model to call out predatory terms
- Guards against hallucination: "If not in the provided clauses, state that"

**REPORT_GENERATION_PROMPT** (for `tos_report`):
- Structured 4-section format (Executive Summary → Scorecard → Top Clauses → Recommendations)
- Appends flagged clause details as additional context

---

### 4.4 LangChain Agent Executor (`executor.py`)

```python
from langchain.agents import create_agent

def get_tos_agent_executor():
    graph = create_agent(
        model=get_llm(),
        tools=tools,           # 6 StructuredTools
        system_prompt="""You are 'TOS Guardian'... 
        When asked to audit or explain terms, choose the appropriate tool 
        and return a highly readable, plain-English legal summary."""
    )
    return graph
```

**Design choice**: `create_agent()` from LangChain creates a **ReAct-style agent graph** (Reason + Act loop). The LLM decides which tool to call based on the user's intent, then formats the tool's output into a natural language response.

**Why not a hardcoded if/else router?** The ReAct agent handles multi-turn conversations, tool chaining (e.g., "ingest this → then scan it → then show me the score"), and ambiguous queries naturally.

---

### 4.5 Streamlit Frontend (`app.py`)

5-tab dashboard with custom CSS for a polished dark-mode UI:

| Tab | Purpose | Key Widgets |
|-----|---------|-------------|
| **Ingest & Parse** | Input URL/PDF, trigger ingestion | `st.text_input`, `st.button` |
| **Risk Scorecard** | Run scan, view grade + dimension breakdown | Grade card, metric cards, expanders |
| **Chat Assistant** | Plain-English Q&A with citations | `st.text_input`, dual-column answer+citations |
| **Semantic Diff** | Compare two document versions | Dual `st.selectbox`, side-by-side diff |
| **Legal Audit Report** | Generate + download markdown report | `st.download_button` |

**LLM Status in Sidebar**: Dynamically detects whether HF token is set, shows connection status, and allows runtime token input without restart.

---

### 4.6 MCP Server (`mcp_server.py`)

Exposes all 6 tools as a **Model Context Protocol** server using stdio transport:

```python
server = Server("tos-guardian")

@server.list_tools()
async def list_tools():
    return [
        types.Tool(
            name="tos_flag",
            description="Autonomously scan...",
            inputSchema={"type": "object", "properties": {...}}
        ),
        # ... 5 more tools
    ]

@server.call_tool()
async def call_tool(name, arguments):
    if name == "tos_ingest":
        return [types.TextContent(type="text", text=tos_ingest(...))]
```

**Why MCP?** This lets AI-powered editors (VS Code, Cursor, Claude Desktop) directly invoke TOS Guardian tools. An AI coding assistant could say: "Scan this Spotify TOS for me" and the MCP server handles it.

---

## 5. Key Design Decisions & Trade-offs

### Decision 1: SQLite + NumPy over Vector DB

```
┌─────────────────────────────────────────────────────────────────┐
│  PROS                          │  CONS                          │
│  • Zero dependencies           │  • O(n) scan per query         │
│  • Single-file portability     │  • No ANN index (FAISS/HNSW)  │
│  • No Docker/service needed    │  • Caps at ~10K-50K clauses    │
│  • Embedding BLOBs in same row │  • No incremental indexing     │
└─────────────────────────────────────────────────────────────────┘
```

**Why it's fine for this use case**: A TOS document is 20–100 clauses. Even with 50 documents, that's 5,000 vectors × 384 dimensions = ~7.7MB of float32 data. NumPy dot products on this are near-instant.

### Decision 2: HuggingFace Inference API over Local Models

```
┌─────────────────────────────────────────────────────────────────┐
│  HF Inference API               │  Local torch+transformers     │
│  • No GPU needed                │  • Fully offline              │
│  • No ~2GB model download       │  • No API latency             │
│  • Free tier sufficient         │  • No rate limits             │
│  • Swap models trivially        │  • Requires GPU for speed     │
└─────────────────────────────────────────────────────────────────┘
```

The free tier of HF Inference API handles the project's volume (a few dozen TOS scans/day) easily. The fallback to LM Studio ensures offline capability.

### Decision 3: Keyword Classification + LLM Risk Assessment

A **two-stage classification** approach:

1. **Stage 1 (Chunker)**: Keyword scoring assigns each clause to one of 6 categories. This is deterministic, fast, and costs nothing.
2. **Stage 2 (LLM via `tos_flag`)**: Only clauses within the 6 categories get LLM-classified. "general" clauses are skipped. This saves API calls.

```
Raw Text → Keyword Scoring → Category Assignment → LLM Risk Classification
           (deterministic, free)                   (paid/slow, only for 6 cats)
```

### Decision 4: SHA256-based Document IDs

```python
doc_id = hashlib.sha256((source + timestamp).encode()).hexdigest()[:16]
```

- **Collision-resistant**: 16 hex chars = 64 bits. Birthday paradox says collisions at ~4B documents. Fine for this use case.
- **Reproducible-ish**: Same source + timestamp → same ID (useful for debugging)
- **URL-safe**: Hex chars only, no encoding needed

### Decision 5: Temperature = 0.1 for Legal Analysis

Legal classification demands **determinism, not creativity**. A clause that waives class action rights should ALWAYS be flagged red. Low temperature (0.1) minimizes variance while still allowing some flexibility for edge cases.

### Decision 6: Embedding Storage as BLOB (not JSON)

```python
# Store: compact binary
embedding_blob = np.array(embedding, dtype=np.float32).tobytes()

# Retrieve: zero-copy view
c_vec = np.frombuffer(clause["embedding"], dtype=np.float32)
```

- **Storage**: 384 × 4 bytes = 1,536 bytes per clause (vs ~4KB as JSON text)
- **Speed**: `np.frombuffer` is O(1) — no parsing, no deserialization

---

## 6. Data Flow Walkthrough

### Scenario: User wants to audit Spotify's TOS

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI
    participant Ingestor as TOSIngestor
    participant Chunker as ClauseAwareSplitter
    participant HF as HF Inference API
    participant DB as SQLite
    participant Agent as LangChain Agent
    participant LLM as Mistral-7B

    User->>UI: Paste Spotify TOS URL + click "Ingest"
    UI->>Ingestor: ingest(source="https://spotify.com/...")
    Ingestor->>Ingestor: scrape_url() → raw HTML → cleaned text
    Ingestor->>Chunker: split_text(raw_text, doc_id)
    Chunker->>Chunker: Regex split at SECTION/Article boundaries
    Chunker->>Chunker: Classify each chunk via keyword scoring
    Chunker-->>Ingestor: List[Document] (50 clauses)

    loop Batch of 32
        Ingestor->>HF: embed_documents(batch_texts)
        HF-->>Ingestor: 32 × 384-dim vectors
    end

    Ingestor->>DB: INSERT into tos_clauses (text, embedding BLOB, type)
    Ingestor-->>UI: doc_id: "a1b2c3d4..."

    User->>UI: Click "Run Risk Scan"
    UI->>Agent: invoke("scan document a1b2c3d4")
    Agent->>Agent: Choose tool: tos_flag
    Agent->>DB: get_clauses(doc_id) → all clauses

    loop Each clause in [arbitration, data_sharing, ...]
        Agent->>LLM: CLAUSE_RISK_PROMPT.format(clause_text=...)
        LLM-->>Agent: {"risk_level": "red", "reason": "...", "user_impact": "..."}
        Agent->>DB: update_clause_risk(id, "red", reason, impact)
    end

    Agent-->>UI: "Scanned 35 clauses, flagged 12 warnings"
    UI->>UI: Render grade card (C), dimension breakdown
```

---

## 7. Scoring & Risk Model

### Scoring Algorithm (`tos_score`)

```python
weights = {"red": 15, "yellow": 5, "green": 0, "unclassified": 0}

# Each dimension starts at 100
dimension_scores = {d: 100 for d in dimensions}

for clause in clauses:
    deduction = weights[clause["risk_level"]]
    dimension_scores[clause["clause_type"]] -= deduction

# Grade mapping
overall = max(0, min(100, 100 - total_deduction))
if overall >= 90: grade = "A"
elif overall >= 80: grade = "B"
elif overall >= 70: grade = "C"
elif overall >= 60: grade = "D"
else: grade = "F"
```

### Why Red = 15 points, Yellow = 5?

- A single **red** clause in a dimension drops it from 100 → 85 (still B-range)
- Two red clauses → 70 (C-range)
- Three reds → 55 (F-range)
- Yellows accumulate but don't single-handedly tank a grade

This weighting reflects the real-world severity: one forced arbitration clause is worse than three minor data collection mentions.

### The 6 Risk Dimensions

| Dimension | What it covers | Example Red Flag |
|-----------|---------------|------------------|
| **Arbitration** | Class action waivers, forced AAA/JAMS | "You waive all rights to a class action lawsuit..." |
| **Data Sharing** | Selling data, ad tracking, third parties | "We may sell your personal data to advertising partners..." |
| **Liability** | Damage caps, indemnity, "as-is" disclaimers | "Maximum liability capped at $50..." |
| **IP Ownership** | Perpetual content licenses | "You grant us a perpetual, irrevocable, worldwide license..." |
| **Unilateral Changes** | Changes without notification | "We may modify these terms at any time without notice..." |
| **Termination** | Account deletion without cause | "We may terminate your account for any reason or no reason..." |

---

## 8. Deployment Strategy

### Primary: HuggingFace Spaces (Streamlit SDK)

```
┌──────────────────────────────────────────────┐
│              HuggingFace Space                │
│  ┌──────────┐  ┌───────────┐  ┌───────────┐  │
│  │ Streamlit│  │ HF Secrets│  │ Ephemeral │  │
│  │   App    │←─│ GEMINI_KEY│  │  SQLite   │  │
│  └──────────┘  └───────────┘  └───────────┘  │
│       ↓                                       │
│  ┌──────────────────────────────────────┐     │
│  │  HuggingFace Inference API (free)     │     │
│  │  Mistral-7B + all-MiniLM-L6-v2       │     │
│  └──────────────────────────────────────┘     │
└──────────────────────────────────────────────┘
```

### Key deployment decisions:

- **`packages.txt`** provides Playwright's Chromium dependencies (libnss3, libgbm, etc.)
- **`st.secrets`** for API keys instead of `.env` (HF Spaces convention)
- **LM Studio fallback removed** on Spaces (can't run local servers)
- **Ephemeral DB notice** warns users data resets on Space restart
- **Embedding pre-warm** downloads the 120MB model at startup, not on first query

### Local Development

```bash
uv venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

---

## 9. Testing & Evaluation

### Test Files

| File | Purpose |
|------|---------|
| `test_agent.py` | End-to-end agent connectivity: LLM ping → agent build → invoke |
| `test_rag.py` | RAG pipeline: chunk → embed → search → verify |
| `test_gemini.py` | Gemini API connectivity test |
| `evaluate_pipeline.py` | Golden dataset with 8 labeled clauses across 3 risk levels |

### Evaluation Dataset (`evaluate_pipeline.py`)

```python
GOLDEN_DATASET = [
    {
        "clause_text": "Any dispute... shall be settled by binding arbitration...",
        "true_category": "arbitration",
        "true_risk": "red",
        "query": "Does the agreement force me into arbitration?"
    },
    # ... 8 total: 2 red, 2 yellow, 2 green, for arbitration/data/liability/IP/changes/termination
]
```

Metrics tracked:
- **Category classification accuracy** (chunker keyword scoring vs ground truth)
- **Risk classification precision/recall** (LLM output vs ground truth)
- **Retrieval precision@k** (semantic search relevance)

---

## 10. Future Roadmap

### Short-term
- [ ] **Persistent storage on HF Spaces** via HF Datasets or external SQLite hosting
- [ ] **PDF upload via Streamlit** (`st.file_uploader`) instead of requiring file paths
- [ ] **Multi-language support** (EU consumer laws, GDPR-specific checks)

### Medium-term
- [ ] **Chrome Extension** — one-click TOS audit on any webpage
- [ ] **Browser-level MCP integration** — scan TOS before you click "I Agree"
- [ ] **User contribution database** — crowd-sourced TOS ratings

### Long-term
- [ ] **Fine-tuned legal BERT model** for clause classification (replace keyword + LLM pipeline)
- [ ] **Real-time TOS monitoring** — alert users when a service updates its terms
- [ ] **Legal jurisdiction awareness** — different risk profiles for EU vs US vs India

---

## Quick Interview Talking Points

1. **"What's the hardest problem you solved?"**
   → Clause-aware chunking. Generic text splitters destroy legal structure. Built a hierarchical regex splitter that preserves section boundaries and classifies by keyword frequency.

2. **"Why SQLite over a vector database?"**
   → TOS documents are small (50–100 clauses each). NumPy cosine similarity on 5,000 vectors is <5ms. No need for FAISS/HNSW overhead. Single-file deployment is a feature, not a limitation.

3. **"How do you prevent LLM hallucinations?"**
   → Multiple strategies: (a) Low temperature (0.1), (b) Structured JSON-only output format, (c) Prompt guardrails ("If not in provided clauses, say so"), (d) All answers cite specific clause numbers, (e) Risk classification is deterministic keyword pre-filtering before LLM.

4. **"What would you change with more time?"**
   → Replace the keyword-scoring classifier with a fine-tuned legal-BERT model. The current approach works but a specialized model would catch edge cases (e.g., clauses that use euphemistic language to hide arbitration terms).

5. **"How does the diff work?"**
   → Cosine similarity between clause embedding pairs across two document versions. Thresholds: >0.98 = unchanged, >0.82 = modified, <0.82 = added/deleted. This catches semantic rewrites that text-based diffs miss (e.g., "we may share data" → "data may be shared by us" = semantically identical).

---

> **Built with**: LangChain · HuggingFace · Streamlit · SQLite · NumPy · BeautifulSoup · Playwright · MCP
>
> **Author**: Bharath Sooryaa
>
> **License**: MIT
