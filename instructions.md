# TOS Guardian Agent — Open Source Stack

## Revised Tech Stack
- **MCP Server:** Python (mcp SDK)
- **Agentic Framework:** LangChain (AgentExecutor + custom tools)
- **Vector Store:** PostgreSQL + pgvector extension
- **Embeddings:** HuggingFace sentence-transformers (local, fully free)
- **LLM Backbone:** LM Studio (local OpenAI-compatible API endpoint)
- **Scraping:** Playwright + BeautifulSoup4
- **Document Parsing:** LangChain document loaders (PDF, HTML, URL)
- **ORM / DB:** psycopg2 + SQLAlchemy

---

## Why This Stack is Fully Free

- **LM Studio** runs any GGUF model locally (Mistral, LLaMA 3, Qwen) and exposes an OpenAI-compatible endpoint at localhost:1234 — zero API cost
- **sentence-transformers** runs embedding models locally on CPU/GPU — no API key, no quota
- **pgvector** is a free Postgres extension — runs in Docker, no cloud needed
- **All LangChain integrations used** (ChatOpenAI pointed at LM Studio, HuggingFaceEmbeddings, PGVector) are open source

---

## LM Studio Configuration

LM Studio runs as a local server that mimics the OpenAI API. In LangChain, point ChatOpenAI at the local endpoint:

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    base_url="http://localhost:1234/v1",
    api_key="lm-studio",           # any string, LM Studio ignores it
    model="mistral-7b-instruct",   # must match model loaded in LM Studio
    temperature=0.1,               # low temp for deterministic legal analysis
)
```

Recommended models to load in LM Studio for this use case:
- **Mistral 7B Instruct Q4** — fast, good instruction following, fits in 8GB VRAM
- **LLaMA 3 8B Instruct Q4** — stronger reasoning, good for clause classification
- **Qwen2.5 7B Instruct Q4** — excellent for structured JSON output tasks

---

## Embedding Configuration

Use HuggingFace sentence-transformers locally. No API key needed, models download once and run fully offline:

```python
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-large-en-v1.5",   # best free model for retrieval
    model_kwargs={"device": "cpu"},         # change to "cuda" if GPU available
    encode_kwargs={"normalize_embeddings": True}
)
```

Recommended embedding models (all free on HuggingFace):
- **BAAI/bge-large-en-v1.5** — top-tier retrieval quality, 1024 dims, best choice
- **BAAI/bge-base-en-v1.5** — lighter, 768 dims, good if CPU-only
- **sentence-transformers/all-MiniLM-L6-v2** — tiny and fast, lower quality but runs anywhere

---

## PostgreSQL + pgvector Setup

Run with Docker Compose — no installation needed:

```yaml
# docker-compose.yml
version: "3.8"
services:
  postgres:
    image: pgvector/pgvector:pg16
    environment:
      POSTGRES_USER: tos_user
      POSTGRES_PASSWORD: tos_pass
      POSTGRES_DB: tos_guardian
    ports:
      - "5432:5432"
    volumes:
      - pgdata:/var/lib/postgresql/data

volumes:
  pgdata:
```

Initialize the schema once the container is running:

```sql
-- init.sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE tos_documents (
    id          SERIAL PRIMARY KEY,
    doc_id      TEXT UNIQUE NOT NULL,
    source_url  TEXT,
    title       TEXT,
    ingest_date TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE tos_clauses (
    id              SERIAL PRIMARY KEY,
    doc_id          TEXT REFERENCES tos_documents(doc_id),
    clause_index    INT,
    clause_text     TEXT,
    clause_type     TEXT,
    risk_level      TEXT DEFAULT 'unclassified',
    embedding       vector(1024),       -- match BAAI/bge-large dims
    metadata        JSONB
);

CREATE INDEX ON tos_clauses
    USING hnsw (embedding vector_cosine_ops);  -- fast ANN search
```

LangChain PGVector connection:

```python
from langchain_postgres import PGVector

CONNECTION_STRING = (
    "postgresql+psycopg://tos_user:tos_pass@localhost:5432/tos_guardian"
)

vector_store = PGVector(
    embeddings=embeddings,
    collection_name="tos_clauses",
    connection=CONNECTION_STRING,
)
```

---

## Folder Structure

```
tos-guardian/
├── docker-compose.yml
├── init.sql
├── requirements.txt
├── config.py                      # all env vars and constants
├── mcp_server.py                  # MCP entry point, tool registration
├── agent/
│   ├── executor.py                # LangChain AgentExecutor setup
│   ├── tools.py                   # all LangChain StructuredTool definitions
│   └── prompts.py                 # all prompt templates
├── rag/
│   ├── ingestor.py                # scrape, parse, chunk, embed, upsert
│   ├── retriever.py               # pgvector hybrid retriever
│   └── chunker.py                 # clause-aware text splitter
├── models/
│   └── schemas.py                 # Pydantic models
├── data/
│   └── dark_patterns.json         # seed knowledge base
└── db/
    ├── connection.py              # SQLAlchemy engine + session
    └── queries.py                 # raw pgvector SQL queries
```

---

## requirements.txt

```
# MCP
mcp

# LangChain core
langchain
langchain-core
langchain-community
langchain-openai          # used to point at LM Studio endpoint
langchain-huggingface     # local HuggingFace embeddings
langchain-postgres        # pgvector integration

# Embeddings (local)
sentence-transformers
torch                     # CPU version fine: pip install torch --index-url https://download.pytorch.org/whl/cpu

# Database
psycopg[binary]
sqlalchemy

# Scraping
playwright
beautifulsoup4
lxml

# Document parsing
pypdf
unstructured

# Utilities
pydantic
python-dotenv
```

---

## config.py

```python
import os
from dotenv import load_dotenv
load_dotenv()

# LM Studio — local, no real key needed
LM_STUDIO_BASE_URL = os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1")
LM_STUDIO_MODEL    = os.getenv("LM_STUDIO_MODEL", "mistral-7b-instruct")

# Embeddings — local HuggingFace model
EMBEDDING_MODEL    = os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5")
EMBEDDING_DEVICE   = os.getenv("EMBEDDING_DEVICE", "cpu")
EMBEDDING_DIMS     = 1024   # bge-large; change to 768 for bge-base

# PostgreSQL + pgvector
POSTGRES_URL = os.getenv(
    "POSTGRES_URL",
    "postgresql+psycopg://tos_user:tos_pass@localhost:5432/tos_guardian"
)

# Chunking
CHUNK_SIZE    = 800
CHUNK_OVERLAP = 100
TOP_K_RETRIEVAL = 6
```

---

## Core Modules

### rag/chunker.py
Custom clause-aware splitter built on top of LangChain's RecursiveCharacterTextSplitter. The separator list is ordered so splits first happen at numbered clause headers matching patterns like "1.", "2.1", "SECTION", "ARTICLE", and ALL CAPS headings. Secondary splits happen at double newlines. Tertiary at single newlines. Character-level splitting is the last resort. Each resulting chunk is post-processed to attach clause_index and a preliminary clause_type label detected by simple keyword matching (e.g. chunks containing "arbitration" or "dispute resolution" are tagged as arbitration type, chunks containing "collect", "share", "sell", "third party" are tagged as data_sharing, and so on).

### rag/ingestor.py
Accepts a URL or local PDF path. For URLs, launches a headless Playwright browser to handle JavaScript-rendered pages, extracts the full page text, then passes it through BeautifulSoup to strip navigation and boilerplate. For PDFs, uses LangChain's PyPDFLoader. Passes cleaned text through the clause-aware chunker. Computes a doc_id as a SHA256 hash of the source URL plus ingest timestamp. Generates embeddings in batches of 32 using HuggingFaceEmbeddings to avoid memory issues. Upserts all clauses into PostgreSQL via the PGVector store, storing clause_text, embedding, and full metadata JSON per row. Inserts a corresponding record into tos_documents.

### rag/retriever.py
Wraps the PGVector store as a LangChain retriever. Supports metadata filtering so every retrieval call is scoped to a specific doc_id — this prevents cross-document contamination when multiple TOS documents are loaded. Uses cosine similarity search with a top-k of 6. For the tos_flag tool, retrieval is additionally filtered by clause_type metadata so each risk dimension only searches its relevant clause category.

### agent/executor.py
Initializes ChatOpenAI pointed at LM Studio. Registers all 6 tools as LangChain StructuredTool instances with full Pydantic input schemas so the agent can handle multi-field inputs. Uses the STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION agent type. Wraps execution in a ConversationBufferMemory keyed per doc_id. Returns the AgentExecutor ready for MCP tool dispatch.

---

## Prompt Templates (agent/prompts.py)

### CLAUSE_RISK_PROMPT
You are a consumer rights legal analyst. Your only job is to classify the risk of a single clause from a Terms of Service document. Classify it as red if it is high risk to the user (waives rights, enables data selling, forces arbitration, claims broad IP ownership), yellow if it is moderate risk or worth the user being aware of, or green if it is neutral or user-friendly. Clause type: {clause_type}. Clause text: {clause_text}. Known dark patterns for reference: {dark_patterns_context}. You must respond with valid JSON only, no preamble. Format: {"risk_level": "red|yellow|green", "reason": "one sentence", "user_impact": "plain English explanation for a non-lawyer"}.

### PLAIN_ENGLISH_QA_PROMPT
You are a consumer rights advocate helping a non-lawyer understand a Terms of Service document. Answer the question below using only the clauses provided. Use simple plain English. If something is bad for the user, say so directly. If the answer is not in the provided clauses, say it is not explicitly stated. Always cite which clause section your answer came from. Question: {question}. Relevant clauses: {context}.

### REPORT_GENERATION_PROMPT
You are writing a TOS audit report for a regular person who wants to know if they should agree to these terms. Write in plain English. Be direct. Do not hedge. If this TOS is predatory or one-sided, say so clearly. Structure the report with exactly these four sections: Executive Summary (max 3 sentences, plain verdict), Risk Scorecard (one line per dimension with score), Top Dangerous Clauses (explain each red flag in plain English as if talking to a friend), Recommendations (what the person should do or watch out for). Risk flags: {flags}. Scorecard: {scorecard}.

---

## MCP Tool Definitions (mcp_server.py)

```python
from mcp.server import Server
from mcp.server.stdio import stdio_server
import mcp.types as types

server = Server("tos-guardian")

@server.list_tools()
async def list_tools():
    return [
        types.Tool(
            name="tos_ingest",
            description="Ingest a TOS document from a URL or PDF path into the vector store",
            inputSchema={
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "URL or local PDF path"},
                    "title":  {"type": "string", "description": "Human-readable name for this document"}
                },
                "required": ["source"]
            }
        ),
        types.Tool(
            name="tos_query",
            description="Ask a plain English question about an ingested TOS document",
            inputSchema={
                "type": "object",
                "properties": {
                    "doc_id":   {"type": "string"},
                    "question": {"type": "string"}
                },
                "required": ["doc_id", "question"]
            }
        ),
        types.Tool(
            name="tos_flag",
            description="Autonomously scan a TOS document and flag risky clauses",
            inputSchema={
                "type": "object",
                "properties": {"doc_id": {"type": "string"}},
                "required": ["doc_id"]
            }
        ),
        types.Tool(
            name="tos_score",
            description="Return a risk scorecard for a TOS document",
            inputSchema={
                "type": "object",
                "properties": {"doc_id": {"type": "string"}},
                "required": ["doc_id"]
            }
        ),
        types.Tool(
            name="tos_diff",
            description="Semantically compare two versions of a TOS document",
            inputSchema={
                "type": "object",
                "properties": {
                    "doc_id_v1": {"type": "string"},
                    "doc_id_v2": {"type": "string"}
                },
                "required": ["doc_id_v1", "doc_id_v2"]
            }
        ),
        types.Tool(
            name="tos_report",
            description="Generate a full plain English audit report for a TOS document",
            inputSchema={
                "type": "object",
                "properties": {"doc_id": {"type": "string"}},
                "required": ["doc_id"]
            }
        ),
    ]

if __name__ == "__main__":
    import asyncio
    asyncio.run(stdio_server(server))
```

---

## Development Phases

**Phase 1 — Infrastructure**
Spin up PostgreSQL with Docker Compose, run init.sql, confirm pgvector extension is active. Download BAAI/bge-large-en-v1.5 via sentence-transformers. Load Mistral 7B Instruct in LM Studio and confirm the /v1/chat/completions endpoint responds.

**Phase 2 — RAG Pipeline**
Build chunker.py and ingestor.py. Test end to end by ingesting the Spotify TOS URL and confirming clauses appear in the tos_clauses table with embeddings. Run a raw cosine similarity query in psql to validate retrieval quality.

**Phase 3 — QA Tool**
Implement tos_query with the retriever and PLAIN_ENGLISH_QA_PROMPT. Test with 10 questions against the ingested Spotify TOS. Tune chunk size and top-k until answers are accurate and well-cited.

**Phase 4 — Agentic Flagging**
Implement tos_flag as an AgentExecutor that loops over all 6 risk dimensions. Validate against known dark patterns in dark_patterns.json. Tune the CLAUSE_RISK_PROMPT until JSON output is consistent.

**Phase 5 — Scoring and Reporting**
Implement tos_score and tos_report. Validate the weighted scoring logic. Tune the REPORT_GENERATION_PROMPT for clarity and directness.

**Phase 6 — MCP Wiring**
Register all tools in mcp_server.py. Connect to Claude Desktop via mcp config. Do an end-to-end test: ingest a TOS URL through Claude, run tos_report, read the output.

**Phase 7 — Version Diffing**
Implement tos_diff. Test by ingesting two snapshots of the same TOS and confirming the diff correctly identifies new or changed clauses.