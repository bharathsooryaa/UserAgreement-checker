import os
import sys
import json
import time

# Add project root to python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.tools import get_llm, extract_text_content
from agent.prompts import CLAUSE_RISK_PROMPT, LABEL_DEFINITIONS
from config import DARK_PATTERNS_JSON

# Import from sibling tests module
from tests.evaluate_pipeline import calculate_metrics, print_metrics_table, invoke_with_retry

def main():
    print("=" * 65)
    print("        TOS;DR Dataset Benchmarking Script")
    print("=" * 65)

    try:
        from datasets import load_dataset
    except ImportError:
        print("\n❌ Error: The 'datasets' library is required to run this benchmark.")
        print("Please install it in your virtual environment:")
        print("    pip install datasets")
        return

    # 1. Load a subset of the TOS dataset from Hugging Face
    print("\n[1] Fetching CodeHima/TOS_Dataset from Hugging Face Hub...")
    try:
        # We load the validation split which is small (415 items) and grab a test subset
        dataset = load_dataset("CodeHima/TOS_Dataset", split="validation")
        print(f"Dataset loaded. Total validation samples: {len(dataset)}")
    except Exception as e:
        print(f"❌ Failed to load dataset from HF: {e}")
        return

    # Map dataset labels to TOS Guardian risk categories
    # clearly_fair -> green
    # potentially_unfair -> yellow
    # clearly_unfair -> red
    label_map = {
        "clearly_fair": "green",
        "potentially_unfair": "yellow",
        "clearly_unfair": "red"
    }

    # 2. Select a balanced sample of clauses for benchmarking
    # We select 5 of each class for a quick evaluation run
    samples = []
    classes_needed = {"clearly_fair": 5, "potentially_unfair": 5, "clearly_unfair": 5}
    
    for row in dataset:
        lbl = row["unfairness_level"]
        if lbl in classes_needed and classes_needed[lbl] > 0:
            samples.append({
                "text": row["sentence"],
                "true_risk": label_map[lbl],
                # Default general categories for prompt context
                "category": "data_sharing" if "collect" in row["sentence"].lower() or "share" in row["sentence"].lower() else "arbitration" if "arbitrat" in row["sentence"].lower() else "liability"
            })
            classes_needed[lbl] -= 1
            
        if sum(classes_needed.values()) == 0:
            break

    print(f"\n[2] Selected {len(samples)} balanced clauses for benchmarking:")
    for idx, s in enumerate(samples):
        print(f"  - Clause {idx:<2} | True Risk: {s['true_risk']:<6} | Preview: '{s['text'][:60]}...'")

    # 3. Load LLM configuration
    llm = get_llm()
    print(f"\n[3] Using LLM: {llm.__class__.__name__}")
    
    # Load seed patterns context
    try:
        with open(DARK_PATTERNS_JSON, "r") as f:
            dark_patterns = json.load(f)
    except Exception:
        dark_patterns = []

    y_true = []
    y_pred = []

    print("\n[4] Running Risk Scanning Evaluations...")
    for idx, s in enumerate(samples):
        text = s["text"]
        true_risk = s["true_risk"]
        category = s["category"]

        # Gemini rate limit sleep if applicable (5 RPM)
        if "Google" in llm.__class__.__name__ and idx > 0:
            print("Sleeping 12s to respect Gemini API rate limits...")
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
        except Exception as e:
            print(f"Error evaluating clause {idx}: {e}")
            pred_risk = "unclassified"

        y_true.append(true_risk)
        y_pred.append(pred_risk)

        print(f"Clause {idx:<2} (true: {true_risk:<6}) -> Predicted: {pred_risk:<12} | {'✅ MATCH' if true_risk == pred_risk else '❌ MISMATCH'}")

    # 4. Print final classification metrics
    available_risks = sorted(list(set(y_true + y_pred)))
    acc, metrics = calculate_metrics(y_true, y_pred, available_risks)
    print_metrics_table("TOS;DR Benchmark Risk Classification Metrics", acc, metrics)

if __name__ == "__main__":
    main()
