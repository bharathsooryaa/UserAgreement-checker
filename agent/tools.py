import json

from langchain_core.tools import StructuredTool
from langchain_huggingface import HuggingFaceEndpoint
from langchain_openai import ChatOpenAI

from config import (
    HF_TOKEN, HF_INFERENCE_MODEL, LM_STUDIO_BASE_URL, LM_STUDIO_MODEL,
    DARK_PATTERNS_JSON
)
from models.schemas import (
    TOSIngestInput, TOSQueryInput, TOSFlagInput, TOSScoreInput, TOSDiffInput, TOSReportInput
)
from rag.ingestor import TOSIngestor
from rag.retriever import TOSRetriever
from db.queries import get_clauses, update_clause_risk, get_document
from agent.prompts import CLAUSE_RISK_PROMPT, PLAIN_ENGLISH_QA_PROMPT, REPORT_GENERATION_PROMPT, LABEL_DEFINITIONS

def extract_text_content(content) -> str:
    """Helper to robustly extract string content from LangChain messages (handles strings, lists of dicts/strings)."""
    if isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, dict):
                text_parts.append(part.get("text", ""))
            elif isinstance(part, str):
                text_parts.append(part)
            else:
                text_parts.append(str(part))
        return "".join(text_parts)
    return str(content)

# Thread-safe global cache for HF Inference connection status
_HF_CACHE = {
    "token": None,
    "model": None,
    "available": None
}

def get_llm():
    """LLM Factory: returns HuggingFace Inference API primary LLM, otherwise falls back to LM Studio."""
    global _HF_CACHE
    
    current_token = HF_TOKEN.strip()
    current_model = HF_INFERENCE_MODEL.strip()
    
    if not current_token:
        return ChatOpenAI(
            base_url=LM_STUDIO_BASE_URL,
            api_key="lm-studio",
            model=LM_STUDIO_MODEL,
            temperature=0.1
        )
    
    # Test model availability if cache is empty or credentials changed
    if (_HF_CACHE["token"] != current_token or 
        _HF_CACHE["model"] != current_model or 
        _HF_CACHE["available"] is None):
        
        _HF_CACHE["token"] = current_token
        _HF_CACHE["model"] = current_model
        
        try:
            test_llm = HuggingFaceEndpoint(
                repo_id=current_model,
                huggingfacehub_api_token=current_token,
                temperature=0.1,
                max_new_tokens=512,
            )
            # Quick connectivity test
            test_llm.invoke("Hi")
            _HF_CACHE["available"] = True
            print(f"HF Inference connection verified for model '{current_model}'.")
        except Exception as e:
            _HF_CACHE["available"] = False
            print(f"HF Inference connection failed: {e}. Falling back to LM Studio...")
            
    if _HF_CACHE["available"]:
        return HuggingFaceEndpoint(
            repo_id=current_model,
            huggingfacehub_api_token=current_token,
            temperature=0.1,
            max_new_tokens=512,
        )
    else:
        return ChatOpenAI(
            base_url=LM_STUDIO_BASE_URL,
            api_key="lm-studio",
            model=LM_STUDIO_MODEL,
            temperature=0.1
        )

# --- Tool Implementations ---

def tos_ingest(source: str, title: str = None) -> str:
    """Ingest a TOS document from a URL or PDF path into the vector store."""
    ingestor = TOSIngestor()
    doc_id = ingestor.ingest(source, title)
    doc_meta = get_document(doc_id)
    return json.dumps({
        "status": "success",
        "doc_id": doc_id,
        "title": doc_meta["title"],
        "source": doc_meta["source_url"]
    })

def tos_query(doc_id: str, question: str) -> str:
    """Ask a plain English question about an ingested TOS document."""
    retriever = TOSRetriever(doc_id=doc_id, k=6)
    relevant_docs = retriever.invoke(question)
    
    if not relevant_docs:
        return "No relevant clauses found in the database. Please scan/ingest the document first."
        
    context = ""
    for d in relevant_docs:
        idx = d.metadata.get("clause_index", "?")
        c_type = d.metadata.get("clause_type", "general")
        context += f"[Clause {idx}] (Category: {c_type})\n{d.page_content}\n\n"
        
    llm = get_llm()
    prompt = PLAIN_ENGLISH_QA_PROMPT.format(question=question, context=context)
    response = llm.invoke(prompt)
    
    return extract_text_content(response.content)

def tos_flag(doc_id: str) -> str:
    """Autonomously scan a TOS document and flag risky clauses."""
    # Load seed dark patterns context
    try:
        with open(DARK_PATTERNS_JSON, "r") as f:
            dark_patterns = json.load(f)
    except Exception:
        dark_patterns = []
        
    # Get all clauses (excluding 'general' or scanning everything)
    clauses = get_clauses(doc_id)
    scan_count = 0
    flagged_count = 0
    
    llm = get_llm()
    
    for c in clauses:
        # Only scan clauses categorized into one of our 6 risk categories
        if c["clause_type"] == "general":
            continue
            
        scan_count += 1
        
        # Get matching seed dark pattern context for this category
        matching_patterns = [p["description"] for p in dark_patterns if p["category"] == c["clause_type"]]
        dp_context = "\n".join(matching_patterns) if matching_patterns else "None"
        
        prompt = CLAUSE_RISK_PROMPT.format(
            label_definitions=LABEL_DEFINITIONS,
            clause_type=c["clause_type"],
            clause_text=c["clause_text"],
            dark_patterns_context=dp_context
        )
        
        try:
            res = llm.invoke(prompt)
            content = extract_text_content(res.content).strip()
            
            # Simple JSON cleaner in case model returns ```json blocks
            if content.startswith("```"):
                content = content.replace("```json", "").replace("```", "").strip()
                
            parsed = json.loads(content)
            
            risk_level = parsed.get("risk_level", "unclassified")
            reason = parsed.get("reason", "")
            user_impact = parsed.get("user_impact", "")
            
            if risk_level in ["red", "yellow"]:
                flagged_count += 1
                
            update_clause_risk(c["id"], risk_level, reason, user_impact)
        except Exception as e:
            print(f"Error scanning clause {c['id']}: {e}")
            
    return json.dumps({
        "status": "success",
        "doc_id": doc_id,
        "scanned_clauses": scan_count,
        "flagged_clauses": flagged_count
    })

def tos_score(doc_id: str) -> str:
    """Calculate and return a risk scorecard for an ingested TOS document."""
    clauses = get_clauses(doc_id)
    
    dimensions = ["arbitration", "data_sharing", "liability", "ip_ownership", "unilateral_changes", "termination"]
    flag_stats = {"red": 0, "yellow": 0, "green": 0, "unclassified": 0}
    dimension_scores = {d: 100 for d in dimensions}
    dimension_flags = {d: {"red": 0, "yellow": 0, "green": 0, "unclassified": 0} for d in dimensions}
    
    # Check if scanned at all
    is_unclassified = all(c["risk_level"] == "unclassified" for c in clauses if c["clause_type"] in dimensions)
    if is_unclassified:
        # Run autonomous flagging first!
        tos_flag(doc_id)
        clauses = get_clauses(doc_id)
        
    weights = {"red": 15, "yellow": 5, "green": 0, "unclassified": 0}
    total_deduction = 0
    
    for c in clauses:
        risk = c["risk_level"]
        flag_stats[risk] += 1
        
        c_type = c["clause_type"]
        if c_type in dimensions:
            dimension_flags[c_type][risk] += 1
            deduction = weights.get(risk, 0)
            dimension_scores[c_type] -= deduction
            total_deduction += deduction
            
    # Normalize
    for d in dimensions:
        dimension_scores[d] = max(0, min(100, dimension_scores[d]))
        
    overall_score = max(0, min(100, 100 - total_deduction))
    
    # Overall Grade
    if overall_score >= 90: grade = "A"
    elif overall_score >= 80: grade = "B"
    elif overall_score >= 70: grade = "C"
    elif overall_score >= 60: grade = "D"
    else: grade = "F"
    
    return json.dumps({
        "overall_score": overall_score,
        "grade": grade,
        "flag_stats": flag_stats,
        "dimension_scores": dimension_scores,
        "dimension_flags": dimension_flags
    })

def tos_diff(doc_id_v1: str, doc_id_v2: str) -> str:
    """
    Semantically compare two versions of a TOS document.
    Identifies Unchanged, Modified, Added, or Deleted clauses via local vector embeddings.
    """
    import numpy as np
    from db.queries import get_clauses
    from db.connection import get_db_connection
    
    # 1. Fetch clauses for both versions
    v1_clauses = get_clauses(doc_id_v1)
    v2_clauses = get_clauses(doc_id_v2)
    
    v1_meta = get_document(doc_id_v1)
    v2_meta = get_document(doc_id_v2)
    
    if not v1_clauses or not v2_clauses:
        return json.dumps({
            "status": "error",
            "message": "One or both documents do not have clauses loaded. Ensure both are ingested."
        })
        
    # Re-retrieve raw embeddings from database connection for comparison
    conn = get_db_connection()
    v1_embs = {}
    v2_embs = {}
    try:
        # Load v1 embeddings
        rows1 = conn.execute("SELECT clause_index, embedding FROM tos_clauses WHERE doc_id = ?", (doc_id_v1,)).fetchall()
        for r in rows1:
            if r["embedding"]:
                v1_embs[r["clause_index"]] = np.frombuffer(r["embedding"], dtype=np.float32)
                
        # Load v2 embeddings
        rows2 = conn.execute("SELECT clause_index, embedding FROM tos_clauses WHERE doc_id = ?", (doc_id_v2,)).fetchall()
        for r in rows2:
            if r["embedding"]:
                v2_embs[r["clause_index"]] = np.frombuffer(r["embedding"], dtype=np.float32)
    finally:
        conn.close()

    added = []
    modified = []
    unchanged = []
    deleted = []
    
    v1_matched_indices = set()
    
    # Track comparison
    for c2 in v2_clauses:
        idx2 = c2["clause_index"]
        emb2 = v2_embs.get(idx2)
        
        if emb2 is None:
            added.append({
                "clause_index": idx2,
                "text": c2["clause_text"],
                "type": c2["clause_type"],
                "status": "added"
            })
            continue
            
        # Find best match in v1
        best_sim = -1.0
        best_idx1 = -1
        best_c1 = None
        
        norm2 = np.linalg.norm(emb2)
        
        for c1 in v1_clauses:
            idx1 = c1["clause_index"]
            emb1 = v1_embs.get(idx1)
            if emb1 is None:
                continue
                
            norm1 = np.linalg.norm(emb1)
            if norm1 == 0 or norm2 == 0:
                sim = 0.0
            else:
                sim = float(np.dot(emb2, emb1) / (norm2 * norm1))
                
            if sim > best_sim:
                best_sim = sim
                best_idx1 = idx1
                best_c1 = c1
                
        # Classify based on similarity thresholds
        if best_sim > 0.98:
            unchanged.append({
                "clause_index_v2": idx2,
                "clause_index_v1": best_idx1,
                "text": c2["clause_text"],
                "type": c2["clause_type"]
            })
            v1_matched_indices.add(best_idx1)
        elif best_sim > 0.82:
            modified.append({
                "clause_index_v2": idx2,
                "clause_index_v1": best_idx1,
                "old_text": best_c1["clause_text"],
                "new_text": c2["clause_text"],
                "type": c2["clause_type"],
                "similarity": best_sim
            })
            v1_matched_indices.add(best_idx1)
        else:
            added.append({
                "clause_index": idx2,
                "text": c2["clause_text"],
                "type": c2["clause_type"]
            })
            
    # Find deleted clauses (in v1 but not matched to any v2 clause)
    for c1 in v1_clauses:
        idx1 = c1["clause_index"]
        if idx1 not in v1_matched_indices:
            deleted.append({
                "clause_index": idx1,
                "text": c1["clause_text"],
                "type": c1["clause_type"]
            })
            
    return json.dumps({
        "status": "success",
        "doc_v1": {"doc_id": doc_id_v1, "title": v1_meta["title"]},
        "doc_v2": {"doc_id": doc_id_v2, "title": v2_meta["title"]},
        "diff_summary": {
            "unchanged_count": len(unchanged),
            "modified_count": len(modified),
            "added_count": len(added),
            "deleted_count": len(deleted)
        },
        "added": added,
        "modified": modified,
        "deleted": deleted
    })

def tos_report(doc_id: str) -> str:
    """Generate a full plain English audit report for a TOS document."""
    # 1. Fetch scorecard
    score_json = tos_score(doc_id)
    score_data = json.loads(score_json)
    
    # 2. Get dangerous clauses (Red/Yellow)
    clauses = get_clauses(doc_id)
    flagged_clauses = [c for c in clauses if c["risk_level"] in ["red", "yellow"]]
    
    # Format dimensions detail for the prompt
    scorecard_str = ""
    for d, score in score_data["dimension_scores"].items():
        flags = score_data["dimension_flags"][d]
        scorecard_str += f"- {d.upper()}: Score: {score}/100 | Flags: Red={flags['red']}, Yellow={flags['yellow']}\n"
        
    # Format stats
    flag_stats_str = f"Red flags = {score_data['flag_stats']['red']}, Yellow flags = {score_data['flag_stats']['yellow']}"
    
    # Generate audit report using the LLM
    llm = get_llm()
    prompt = REPORT_GENERATION_PROMPT.format(
        risk_grade=score_data["grade"],
        flags=flag_stats_str,
        scorecard=scorecard_str
    )
    
    # Append the list of actual flagged clauses as additional prompt context so the LLM writes specific breakdowns!
    clauses_context = "\n--- Flagged Clauses ---\n"
    for idx, c in enumerate(flagged_clauses[:15]): # Limit context count to fit token limits
        clauses_context += f"Category: {c['clause_type'].upper()} | Risk: {c['risk_level'].upper()} | Clause {c['clause_index']}:\n"
        clauses_context += f"Text: {c['clause_text']}\n"
        clauses_context += f"Reason: {c['risk_reason']}\n\n"
        
    response = llm.invoke(prompt + clauses_context)
    return extract_text_content(response.content)

# --- LangChain StructuredTools Wrapper Registry ---

tools = [
    StructuredTool.from_function(
        func=tos_ingest,
        name="tos_ingest",
        description="Ingest a Terms of Service agreement from a web URL or a local PDF file path into the vector database.",
        args_schema=TOSIngestInput
    ),
    StructuredTool.from_function(
        func=tos_query,
        name="tos_query",
        description="Ask an agentic plain English question about an ingested TOS document. Scopes search only to that document.",
        args_schema=TOSQueryInput
    ),
    StructuredTool.from_function(
        func=tos_flag,
        name="tos_flag",
        description="Autonomously scan an ingested TOS document and flag risky/predatory legal clauses using custom patterns.",
        args_schema=TOSFlagInput
    ),
    StructuredTool.from_function(
        func=tos_score,
        name="tos_score",
        description="Return a risk scorecard with numeric evaluations for 6 risk categories (IP, arbitration, data sharing, etc.).",
        args_schema=TOSScoreInput
    ),
    StructuredTool.from_function(
        func=tos_diff,
        name="tos_diff",
        description="Compare two ingested versions of a TOS document semantically using embeddings to track modified or added clauses.",
        args_schema=TOSDiffInput
    ),
    StructuredTool.from_function(
        func=tos_report,
        name="tos_report",
        description="Generate a complete, high-quality, plain-English legal audit report highlighting all consumer risks.",
        args_schema=TOSReportInput
    )
]
