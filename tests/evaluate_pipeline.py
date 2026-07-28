import os
import sys
import json
import numpy as np

# Add project root to python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.chunker import ClauseAwareSplitter
from agent.tools import get_llm, extract_text_content
from agent.prompts import CLAUSE_RISK_PROMPT, LABEL_DEFINITIONS
from db.connection import init_db
from db.queries import insert_document, semantic_search, get_clauses
from rag.ingestor import TOSIngestor
from config import DARK_PATTERNS_JSON

# ---------------------------------------------------------
# 1. EVALUATION GOLDEN DATASET
# ---------------------------------------------------------
# A reference set of legal clauses across categories and risk levels
GOLDEN_DATASET = [
    {
        "clause_text": "Any dispute, controversy or claim arising out of or relating to this contract, including its formation or breach, shall be settled by binding arbitration in accordance with the Arbitration Rules of the American Arbitration Association in Delaware, and you waive all rights to a class action lawsuit or jury trial.",
        "true_category": "arbitration",
        "true_risk": "red",
        "query": "Does the agreement force me into arbitration or take away my right to a class action?"
    },
    {
        "clause_text": "We collect personal data that you provide to us, including email address and usage logs. We reserve the right to share, sell, lease or rent this personal information, device identifiers, and browsing history with our advertising partners and third parties without notice for marketing purposes.",
        "true_category": "data_sharing",
        "true_risk": "red",
        "query": "Does the company sell or share my personal data with advertisers?"
    },
    {
        "clause_text": "IN NO EVENT SHALL THE COMPANY BE LIABLE FOR ANY INDIRECT, INCIDENTAL, SPECIAL, CONSEQUENTIAL OR PUNITIVE DAMAGES, OR ANY LOSS OF PROFITS OR REVENUES, AND THE MAXIMUM LIABILITY OF THE COMPANY FOR ANY CLAIMS UNDER THIS AGREEMENT IS CAPPED AT FIFTY DOLLARS ($50).",
        "true_category": "liability",
        "true_risk": "red",
        "query": "Is there a limit on how much money I can sue the company for?"
    },
    {
        "clause_text": "By posting user-generated content, images, reviews, or comments, you grant the company a perpetual, royalty-free, worldwide, sub-licensable, transferable, and irrevocable license to edit, reproduce, modify, distribute, publish, and sell your content in any media.",
        "true_category": "ip_ownership",
        "true_risk": "red",
        "query": "Do I give up the rights to my uploaded content or photos?"
    },
    {
        "clause_text": "We reserve the right to change, modify, update, or discontinue these Terms of Service or our pricing at any time at our sole discretion without prior notification. Your continued use of our service after changes are posted constitutes your acceptance. It is your responsibility to check these terms periodically.",
        "true_category": "unilateral_changes",
        "true_risk": "yellow",
        "query": "Can the company change the terms of service or pricing whenever they want without letting me know?"
    },
    {
        "clause_text": "We may terminate or suspend your account, access to the services, and delete all user-generated content immediately, without notice or liability, for any reason or no reason at all, in our sole and absolute discretion.",
        "true_category": "termination",
        "true_risk": "yellow",
        "query": "Can my account be banned or my content deleted without any warning?"
    },
    {
        "clause_text": "You may terminate your account and close your profile at any time by navigating to your settings dashboard and clicking 'Delete Account'. Upon deletion, we will purge your personal database records within 30 days.",
        "true_category": "general",
        "true_risk": "green",
        "query": "How do I close my account and what happens to my data?"
    },
    {
        "clause_text": "Our customer support team is available from 9 AM to 5 PM EST Monday through Friday. You can contact support by emailing support@company.com or by filing a ticket through our website help desk.",
        "true_category": "general",
        "true_risk": "green",
        "query": "What are the customer support hours and email?"
    }
]

# ---------------------------------------------------------
# 2. METRICS CALCULATION UTILITIES
# ---------------------------------------------------------
def calculate_metrics(y_true, y_pred, labels):
    """Calculate classification metrics (Precision, Recall, F1, Accuracy) per class."""
    metrics = {}
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        metrics[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(1 for t in y_true if t == label)
        }
        
    overall_acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true) if len(y_true) > 0 else 0.0
    return overall_acc, metrics

def print_metrics_table(title, overall_acc, metrics):
    """Print standard classification metrics table."""
    print(f"\n=== {title} ===")
    print(f"Overall Accuracy: {overall_acc * 100:.2f}%")
    print(f"{'-' * 70}")
    print(f"{'Class':<22} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'Support':<8}")
    print(f"{'-' * 70}")
    for label, m in metrics.items():
        print(f"{label:<22} | {m['precision'] * 100:>8.1f}% | {m['recall'] * 100:>8.1f}% | {m['f1'] * 100:>8.1f}% | {m['support']:<8}")
    print(f"{'-' * 70}")

# ---------------------------------------------------------
# 3. EVALUATION RUNNERS
# ---------------------------------------------------------
def evaluate_chunker_classifier():
    """Evaluate keyword-based category classifier on the golden clauses."""
    print("\n--- Running Chunker Category Classifier Evaluation ---")
    splitter = ClauseAwareSplitter()
    
    y_true = []
    y_pred = []
    
    for case in GOLDEN_DATASET:
        text = case["clause_text"]
        true_cat = case["true_category"]
        
        # Splitter classify
        pred_cat = splitter._classify_chunk(text)
        
        y_true.append(true_cat)
        y_pred.append(pred_cat)
        
        print(f"Clause (true: {true_cat:<18}) -> Classified as: {pred_cat:<18} | {'✅ MATCH' if true_cat == pred_cat else '❌ MISMATCH'}")
        
    categories = sorted(list(set(y_true + y_pred)))
    acc, metrics = calculate_metrics(y_true, y_pred, categories)
    print_metrics_table("Chunker Category Classification Metrics", acc, metrics)

def invoke_with_retry(llm, prompt, max_retries=3, initial_delay=8):
    import time
    delay = initial_delay
    for attempt in range(max_retries):
        try:
            return llm.invoke(prompt)
        except Exception as e:
            err_str = str(e)
            is_rate_limit = any(term in err_str or term in err_str.lower() for term in ["429", "503", "quota", "exhausted", "overloaded", "busy"])
            if is_rate_limit and attempt < max_retries - 1:
                print(f"  [API Rate Limit/Busy] Status: {err_str[:80]}... Retrying in {delay} seconds (Attempt {attempt+1}/{max_retries})...")
                time.sleep(delay)
                delay *= 2
            else:
                raise e

def evaluate_llm_risk_scanner():
    """Evaluate LLM Risk Level Scanner (Red, Yellow, Green)."""
    print("\n--- Running LLM Risk Scanner Evaluation ---")
    import time
    
    # Load seed patterns context
    try:
        with open(DARK_PATTERNS_JSON, "r") as f:
            dark_patterns = json.load(f)
    except Exception:
        dark_patterns = []
        
    llm = get_llm()
    print(f"Using LLM: {llm.__class__.__name__}")
    
    y_true = []
    y_pred = []
    
    for idx, case in enumerate(GOLDEN_DATASET):
        text = case["clause_text"]
        true_risk = case["true_risk"]
        category = case["true_category"]
        
        # Free-tier rate limit is 5 RPM (1 request per 12 seconds).
        # We add a 12-second delay between iterations to avoid rate limit spikes.
        if "Google" in llm.__class__.__name__ and idx > 0:
            print(f"Sleeping 12s to respect Gemini API rate limits...")
            time.sleep(12)
            
        matching_patterns = [p["description"] for p in dark_patterns if p["category"] == category]
        dp_context = "\n".join(matching_patterns) if matching_patterns else "None"
        
        prompt = CLAUSE_RISK_PROMPT.format(
            label_definitions=LABEL_DEFINITIONS,
            clause_type=category,
            clause_text=text,
            dark_patterns_context=dp_context
        )
        
        try:
            res = invoke_with_retry(llm, prompt)
            content = extract_text_content(res.content).strip()
            
            if content.startswith("```"):
                content = content.replace("```json", "").replace("```", "").strip()
                
            parsed = json.loads(content)
            pred_risk = parsed.get("risk_level", "unclassified").lower()
            pred_reason = parsed.get("reason", "(no reason provided)")
            pred_impact = parsed.get("user_impact", "(no impact provided)")
        except Exception as e:
            print(f"Error evaluating clause {idx}: {e}")
            pred_risk = "unclassified"
            pred_reason = "(parse error)"
            pred_impact = "(parse error)"
            
        y_true.append(true_risk)
        y_pred.append(pred_risk)
        
        match = "✅ MATCH" if true_risk == pred_risk else "❌ MISMATCH"
        print(f"Clause {idx} (true: {true_risk:<6}) -> Pred: {pred_risk:<12} | {match}")
        print(f"  Reason:      {pred_reason}")
        print(f"  User Impact: {pred_impact}")
        
    risks = ["red", "yellow", "green"]
    # Filter only risks present
    available_risks = sorted(list(set(y_true + y_pred)))
    acc, metrics = calculate_metrics(y_true, y_pred, available_risks)
    print_metrics_table("LLM Risk Level Classification Metrics", acc, metrics)

def evaluate_retriever():
    """Evaluate Retriever hit rate and MRR on the ingested dataset."""
    print("\n--- Running Retriever (RAG) Evaluation ---")
    
    # 1. Setup temporary database entries
    init_db()
    ingestor = TOSIngestor()
    
    # Combine golden clauses into a document
    document_text = "\n\n".join([f"SECTION {idx}.\n{c['clause_text']}" for idx, c in enumerate(GOLDEN_DATASET)])
    temp_file = "eval_temp_tos.txt"
    
    with open(temp_file, "w") as f:
        f.write(document_text)
        
    try:
        print("Ingesting evaluation dataset into SQLite database...")
        doc_id = ingestor.ingest(temp_file, "Evaluation Golden Dataset Doc")
        print(f"Ingested document ID: {doc_id}")
        
        # 2. Query retriever and compute hit-rate / MRR
        # We will search using embeddings
        hits = 0
        mrr_sum = 0.0
        k = 3 # Evaluate Recall@3 / HitRate@3
        
        print(f"\nEvaluating Retrieval Performance (Top-{k}):")
        print(f"{'-' * 90}")
        print(f"{'User Query':<50} | {'Expected idx':<12} | {'Found at':<8} | {'MRR':<5}")
        print(f"{'-' * 90}")
        
        for idx, case in enumerate(GOLDEN_DATASET):
            query = case["query"]
            expected_clause_text = case["clause_text"]
            
            # Search db using query embedding
            query_emb = ingestor.embeddings.embed_query(query)
            results = semantic_search(doc_id, query_emb, limit=k)
            
            found_rank = -1
            for rank, r in enumerate(results):
                # Check if retrieved clause contains the expected text
                if expected_clause_text.strip() in r["clause_text"]:
                    found_rank = rank + 1
                    break
                    
            if found_rank != -1:
                hits += 1
                reciprocal_rank = 1.0 / found_rank
                mrr_sum += reciprocal_rank
                found_str = f"Rank {found_rank}"
            else:
                reciprocal_rank = 0.0
                found_str = "Not Found"
                
            print(f"{query[:48]:<50} | Clause {idx:<7} | {found_str:<8} | {reciprocal_rank:.2f}")
            
        hit_rate = hits / len(GOLDEN_DATASET)
        mrr = mrr_sum / len(GOLDEN_DATASET)
        
        print(f"{'-' * 90}")
        print(f"Hit Rate @ {k}: {hit_rate * 100:.2f}%")
        print(f"Mean Reciprocal Rank (MRR) @ {k}: {mrr:.4f}")
        print(f"{'-' * 90}")
    
    finally:
        # Clean up temp file
        if os.path.exists(temp_file):
            os.remove(temp_file)
    
    # Clean up evaluation document from DB is omitted but you can clear db entries or keep them for verification.

def main():
    print("=" * 60)
    print("      TOS Guardian Pipeline Performance Evaluation")
    print("=" * 60)
    
    # Run evaluations
    evaluate_chunker_classifier()
    
    # Check if Gemini key is available for LLM risk scanner evaluation
    if not os.getenv("GEMINI_API_KEY"):
        print("\n⚠️ WARNING: GEMINI_API_KEY not found in environment. LLM evaluation will fall back to local LM Studio if available.")
    
    evaluate_llm_risk_scanner()
    evaluate_retriever()
    
    print("\nEvaluation completed successfully.")

if __name__ == "__main__":
    main()
