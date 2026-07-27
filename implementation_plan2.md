Here's the deployment plan:

Plan: Deploy TOS Guardian to Hugging Face Spaces
TL;DR: Deploy the Streamlit app to a Hugging Face Space. The core changes are: add HF-specific config files, remove LM Studio fallback (can't run a local LLM on HF), wire Gemini API via HF Secrets, and handle Playwright's browser dependency.

Phase 1: HF-Specific Config Files
1. Create packages.txt — Debian system packages that Hugging Face needs to run headless Chromium (Playwright scraping):

2. Create .streamlit/config.toml — minimal Streamlit server config for HF:

3. Update requirements.txt — the current one is missing langchain-huggingface. Also consider trimming datasets and torchvision from pyproject.toml since they're heavy and unused.

Phase 2: Code Changes
4. Modify config.py — add HF Secrets support. On Spaces, GEMINI_API_KEY comes from st.secrets, not just .env:

Try st.secrets["GEMINI_API_KEY"] first, fall back to os.getenv
5. Modify tools.py get_llm() — remove LM Studio fallback. HF Spaces can't run a local LLM server. If no Gemini key is set, raise a clear error instead of pointing at a nonexistent localhost:1234.

6. Playwright browser auto-install in app.py — run playwright install chromium on startup if not present, using a simple subprocess check.

Phase 3: App Robustness
7. Embedding model pre-warm — the all-MiniLM-L6-v2 model downloads ~120MB on first use. Add a one-time preload at app startup so users don't hit a long wait on first query.

8. Ephemeral DB notice — HF Spaces restart periodically and wipe the SQLite DB. Add a small banner in the UI: "Documents are stored temporarily and reset on Space restart."

Phase 4: HF Space Setup (manual)
9. Create the Space on huggingface.co, choose Streamlit SDK, push the code, set GEMINI_API_KEY as a Secret, and it auto-deploys.

What Happens to Each File
File	Change
packages.txt	NEW — system deps
.streamlit/config.toml	NEW — server config
requirements.txt	MODIFY — add missing deps
pyproject.toml	MODIFY — trim unused heavy deps
config.py	MODIFY — st.secrets for API key
tools.py	MODIFY — remove LM Studio fallback
app.py	MODIFY — Playwright install, DB notice, embedding pre-warm
README.md	MODIFY — deploy instructions
mcp_server.py	NO CHANGE — stays for local MCP use
Key Decisions
LM Studio removed — HF can't run local LLMs. Gemini API is the only option, but users can paste their own key in the UI.
SQLite is ephemeral — data resets on restart. A UI banner warns users. Persistent storage via HF Datasets could be a follow-up.
CPU-only works fine — all-MiniLM-L6-v2 runs fast on CPU, no paid GPU needed.
Verification
Push → check HF build logs (pip install, playwright install succeed)
Open Space URL → app loads, no errors
Enter Gemini key in sidebar → "Active" status shown
Ingest a URL → scraping works, clauses appear
Run risk scan → LLM classifies, scorecard renders
Factory rebuild → app restarts cleanly
Does this plan look good? Anything you'd like to change — for example, would you want persistent DB storage from the start (more complex) or are you happy with the ephemeral approach?