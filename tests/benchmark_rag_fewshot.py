"""
RAG-as-Few-Shot Benchmark for TOS Clause Risk Classification.

Compares two strategies on a stratified 70-15-15 split of CodeHima/TOS_Dataset:
  1. Zero-shot: bare prompt with risk definitions
  2. RAG-few-shot: top-k semantically similar labeled clauses retrieved
     from the training set and injected as dynamic examples.

Usage:
    python tests/benchmark_rag_fewshot.py [--k 3] [--limit 0]
"""
import os
import sys
import json
import time
import argparse
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.model_selection import train_test_split
from sentence_transformers import SentenceTransformer

from agent.tools import get_llm, extract_text_content
from agent.prompts import RAG_FEWSHOT_PROMPT, ZERO_SHOT_PROMPT, LABEL_DEFINITIONS
from tests.evaluate_pipeline import calculate_metrics, print_metrics_table, invoke_with_retry
from config import EMBEDDING_MODEL

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

LABEL_MAP = {
    "clearly_fair": "green",
    "potentially_unfair": "yellow",
    "clearly_unfair": "red",
}

def _load_combined_dataset():
    """Load and merge all CodeHima splits into a single list of {text, label}."""
    from datasets import load_dataset
    ds = load_dataset("CodeHima/TOS_Dataset")
    rows = []
    for split_name in ("train", "validation", "test"):
        for row in ds[split_name]:
            label = LABEL_MAP.get(row["unfairness_level"])
            if label is None:
                continue
            rows.append({"text": row["sentence"].strip(), "label": label})
    return rows


def _format_example(text: str, label: str, idx: int) -> str:
    """Render one retrieved example for the few-shot prompt."""
    return (
        f"Example {idx}:\n"
        f'Clause: "{text}"\n'
        f"Risk: {label}\n"
    )


def _parse_response(content: str):
    """Extract risk_level, reason, user_impact, and reasoning from LLM JSON response.

    Returns (risk_level, reason, user_impact, reasoning) tuple.
    """
    text = extract_text_content(content).strip()
    # strip markdown fences
    for fence in ("```json", "```"):
        if text.startswith(fence):
            text = text[len(fence):].strip()
        if text.endswith("```"):
            text = text[:-3].strip()
    try:
        parsed = json.loads(text)
        risk_level = parsed.get("risk_level", "unclassified").lower()
        reasoning = parsed.get("reasoning", "(no reasoning provided)")
        reason = parsed.get("reason", "")
        user_impact = parsed.get("user_impact", "")

        # Fall back to first sentence of reasoning if reason is missing/empty
        if not reason and reasoning and reasoning != "(no reasoning provided)":
            reason = reasoning.split(".")[0].strip() + "."

        return (risk_level, reason or "(no reason provided)",
                user_impact or "(no impact provided)", reasoning)
    except (json.JSONDecodeError, AttributeError):
        return ("unclassified", "(parse error)", "(parse error)", "(parse error)")


# ---------------------------------------------------------------------------
# core benchmark
# ---------------------------------------------------------------------------

def benchmark_zero_shot(llm, samples, label_set):
    """Run zero-shot classification on every sample.

    Returns (y_true, y_pred, y_reasons, y_impacts, y_reasonings).
    """
    y_true, y_pred, y_reasons, y_impacts, y_reasonings = [], [], [], [], []
    n = len(samples)
    for idx, s in enumerate(samples):
        prompt = ZERO_SHOT_PROMPT.format(
            label_definitions=LABEL_DEFINITIONS,
            clause_text=s["text"],
        )
        try:
            res = invoke_with_retry(llm, prompt)
            pred, reason, impact, reasoning = _parse_response(res.content)
        except Exception as e:
            print(f"  [zero-shot] error on sample {idx}: {e}")
            pred, reason, impact, reasoning = "unclassified", "(invoke error)", "(invoke error)", "(invoke error)"
        y_true.append(s["label"])
        y_pred.append(pred)
        y_reasons.append(reason)
        y_impacts.append(impact)
        y_reasonings.append(reasoning)
        match = "✅" if pred == s["label"] else "❌"
        print(f"  [{idx+1}/{n}] {match} True={s['label']:<7} Pred={pred:<12} | {reason[:100]}")
    return y_true, y_pred, y_reasons, y_impacts, y_reasonings


def benchmark_rag_fewshot(llm, samples, train_texts, train_labels,
                          train_embeddings, embedder, k):
    """Run RAG-few-shot: for each sample, retrieve top-k train neighbours.

    Returns (y_true, y_pred, y_reasons, y_impacts, y_reasonings).
    """
    y_true, y_pred, y_reasons, y_impacts, y_reasonings = [], [], [], [], []
    n = len(samples)
    for idx, s in enumerate(samples):
        # embed query  →  cosine similarity  →  top-k
        q_emb = embedder.encode([s["text"]], normalize_embeddings=True)
        sims = np.dot(q_emb, train_embeddings.T).flatten()          # (N,)
        top_k_idx = np.argpartition(-sims, k - 1)[:k]
        top_k_idx = top_k_idx[np.argsort(-sims[top_k_idx])]         # sort desc

        examples = "\n\n".join(
            _format_example(train_texts[i], train_labels[i], j + 1)
            for j, i in enumerate(top_k_idx)
        )

        prompt = RAG_FEWSHOT_PROMPT.format(
            label_definitions=LABEL_DEFINITIONS,
            few_shot_examples=examples,
            clause_text=s["text"],
        )
        try:
            res = invoke_with_retry(llm, prompt)
            pred, reason, impact, reasoning = _parse_response(res.content)
        except Exception as e:
            print(f"  [rag-fewshot] error on sample {idx}: {e}")
            pred, reason, impact, reasoning = "unclassified", "(invoke error)", "(invoke error)", "(invoke error)"

        y_true.append(s["label"])
        y_pred.append(pred)
        y_reasons.append(reason)
        y_impacts.append(impact)
        y_reasonings.append(reasoning)
        match = "✅" if pred == s["label"] else "❌"
        print(f"  [{idx+1}/{n}] {match} True={s['label']:<7} Pred={pred:<12} | {reason[:100]}")
    return y_true, y_pred, y_reasons, y_impacts, y_reasonings


def benchmark_rag_fewshot_balanced(llm, samples, train_texts, train_labels,
                                   train_embeddings, embedder):
    """Run RAG-few-shot with label-balanced retrieval: exactly 1 example per label.

    Groups training set by label, retrieves the most similar example from each
    label group (green, yellow, red). Guarantees the model sees all three labels
    as anchors rather than being pulled toward whichever label dominates the
    similarity results.

    Returns (y_true, y_pred, y_reasons, y_impacts, y_reasonings).
    """
    # Build per-label index
    train_texts_arr = np.array(train_texts)
    train_labels_arr = np.array(train_labels)
    unique_labels = sorted(set(train_labels))
    label_indices = {}
    label_embs = {}
    for lbl in unique_labels:
        mask = train_labels_arr == lbl
        label_indices[lbl] = np.where(mask)[0]
        label_embs[lbl] = train_embeddings[mask]

    y_true, y_pred, y_reasons, y_impacts, y_reasonings = [], [], [], [], []
    n = len(samples)
    for idx, s in enumerate(samples):
        q_emb = embedder.encode([s["text"]], normalize_embeddings=True)

        # Retrieve top-1 from each label group
        retrieved_indices = []
        for lbl in unique_labels:
            if len(label_indices[lbl]) == 0:
                continue
            sims = np.dot(q_emb, label_embs[lbl].T).flatten()
            best_local = int(np.argmax(sims))
            best_global = int(label_indices[lbl][best_local])
            retrieved_indices.append((best_global, float(sims[best_local])))

        # Sort by similarity (descending)
        retrieved_indices.sort(key=lambda x: -x[1])

        examples = "\n\n".join(
            _format_example(train_texts[i], train_labels[i], j + 1)
            for j, (i, _) in enumerate(retrieved_indices)
        )

        prompt = RAG_FEWSHOT_PROMPT.format(
            label_definitions=LABEL_DEFINITIONS,
            few_shot_examples=examples,
            clause_text=s["text"],
        )
        try:
            res = invoke_with_retry(llm, prompt)
            pred, reason, impact, reasoning = _parse_response(res.content)
        except Exception as e:
            print(f"  [rag-balanced] error on sample {idx}: {e}")
            pred, reason, impact, reasoning = "unclassified", "(invoke error)", "(invoke error)", "(invoke error)"

        y_true.append(s["label"])
        y_pred.append(pred)
        y_reasons.append(reason)
        y_impacts.append(impact)
        y_reasonings.append(reasoning)
        match = "✅" if pred == s["label"] else "❌"
        print(f"  [{idx+1}/{n}] {match} True={s['label']:<7} Pred={pred:<12} | {reason[:100]}")
    return y_true, y_pred, y_reasons, y_impacts, y_reasonings


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="RAG-as-Few-Shot TOS Benchmark")
    parser.add_argument("--k", type=int, default=3, help="Number of few-shot examples (default: 3)")
    parser.add_argument("--limit", type=int, default=0, help="Cap test samples (0 = all)")
    parser.add_argument("--skip-zero-shot", action="store_true", help="Skip the zero-shot baseline run")
    parser.add_argument("--modes", type=str, default="all",
                        choices=["all", "zero-shot", "rag-similarity", "rag-balanced"],
                        help="Which modes to run (default: all)")
    parser.add_argument("--output", type=str, default="benchmark_results.json", help="Save per-sample results to JSON file")
    args = parser.parse_args()

    print("=" * 70)
    print("     RAG-as-Few-Shot Benchmark  |  k=%d" % args.k)
    print("=" * 70)

    # ── 1. Load & split ──────────────────────────────────────────────
    print("\n[1] Loading CodeHima/TOS_Dataset (all splits) …")
    rows = _load_combined_dataset()
    print(f"    Total usable samples: {len(rows)}")

    texts = [r["text"] for r in rows]
    labels = [r["label"] for r in rows]

    # 70 % train, 30 % temp  →  then split temp into 50/50 → 15/15
    train_t, temp_t, train_l, temp_l = train_test_split(
        texts, labels, test_size=0.30, random_state=42, stratify=labels)
    val_t, test_t, val_l, test_l = train_test_split(
        temp_t, temp_l, test_size=0.50, random_state=42, stratify=temp_l)

    print(f"    Train: {len(train_t)}  |  Val: {len(val_t)}  |  Test: {len(test_t)}")

    # ── 2. Embed training set ────────────────────────────────────────
    print(f"\n[2] Embedding training set with {EMBEDDING_MODEL} …")
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    train_embeddings = embedder.encode(
        train_t, normalize_embeddings=True, show_progress_bar=True
    )  # shape (train_N, 384)

    # ── 3. LLM ───────────────────────────────────────────────────────
    llm = get_llm()
    print(f"\n[3] LLM: {llm.__class__.__name__}")

    # build test samples, class-balanced when --limit is used
    test_samples = [{"text": t, "label": l} for t, l in zip(test_t, test_l)]
    if args.limit > 0:
        # class-balanced sampling
        by_label = {}
        for s in test_samples:
            by_label.setdefault(s["label"], []).append(s)
        per_class = max(1, args.limit // len(by_label))
        balanced = []
        for lbl in sorted(by_label):
            balanced.extend(by_label[lbl][:per_class])
        test_samples = balanced[:args.limit]
    print(f"    Evaluating on {len(test_samples)} test clauses")
    from collections import Counter
    print(f"    Class distribution: {dict(Counter(s['label'] for s in test_samples))}")

    label_set = sorted(set(train_l + val_l + test_l))

    # ── 4. Zero-shot baseline ────────────────────────────────────────
    zs_y_true, zs_y_pred, zs_y_reasons, zs_y_impacts, zs_y_reasonings = None, None, None, None, None
    zs_acc, zs_metrics = None, None

    run_zs = args.modes in ("all", "zero-shot") and not args.skip_zero_shot
    if run_zs:
        print("\n[4a] Running ZERO-SHOT baseline …")
        zs_y_true, zs_y_pred, zs_y_reasons, zs_y_impacts, zs_y_reasonings = benchmark_zero_shot(llm, test_samples, label_set)
        zs_acc, zs_metrics = calculate_metrics(zs_y_true, zs_y_pred, label_set)
        print_metrics_table("Zero-Shot Baseline", zs_acc, zs_metrics)

    # ── 5. RAG-few-shot (similarity) ─────────────────────────────────
    fs_y_true, fs_y_pred, fs_y_reasons, fs_y_impacts, fs_y_reasonings = None, None, None, None, None
    fs_acc, fs_metrics = None, None

    run_fs = args.modes in ("all", "rag-similarity")
    if run_fs:
        print(f"\n[4b] Running RAG-FEW-SHOT similarity (k={args.k}) …")
        fs_y_true, fs_y_pred, fs_y_reasons, fs_y_impacts, fs_y_reasonings = benchmark_rag_fewshot(
            llm, test_samples, train_t, train_l, train_embeddings, embedder, args.k,
        )
        fs_acc, fs_metrics = calculate_metrics(fs_y_true, fs_y_pred, label_set)
        print_metrics_table(f"RAG-Few-Shot similarity (k={args.k})", fs_acc, fs_metrics)

    # ── 6. RAG-few-shot (balanced) ───────────────────────────────────
    bal_y_true, bal_y_pred, bal_y_reasons, bal_y_impacts, bal_y_reasonings = None, None, None, None, None
    bal_acc, bal_metrics = None, None

    run_bal = args.modes in ("all", "rag-balanced")
    if run_bal:
        print("\n[4c] Running RAG-FEW-SHOT balanced (1 per label) …")
        bal_y_true, bal_y_pred, bal_y_reasons, bal_y_impacts, bal_y_reasonings = benchmark_rag_fewshot_balanced(
            llm, test_samples, train_t, train_l, train_embeddings, embedder,
        )
        bal_acc, bal_metrics = calculate_metrics(bal_y_true, bal_y_pred, label_set)
        print_metrics_table("RAG-Few-Shot balanced (1/label)", bal_acc, bal_metrics)

    # ── 7. Side-by-side summary ──────────────────────────────────────
    print("\n" + "=" * 70)
    print("                     COMPARISON SUMMARY")
    print("=" * 70)
    if zs_acc is not None:
        print(f"  Zero-Shot          Accuracy: {zs_acc*100:.1f}%")
        for lbl in label_set:
            print(f"    {lbl:<8}  F1: {zs_metrics[lbl]['f1']*100:.1f}%")
    if fs_acc is not None:
        print(f"  RAG-Similarity     Accuracy: {fs_acc*100:.1f}%  (k={args.k})")
        for lbl in label_set:
            print(f"    {lbl:<8}  F1: {fs_metrics[lbl]['f1']*100:.1f}%")
    if bal_acc is not None:
        print(f"  RAG-Balanced       Accuracy: {bal_acc*100:.1f}%  (1/label)")
        for lbl in label_set:
            print(f"    {lbl:<8}  F1: {bal_metrics[lbl]['f1']*100:.1f}%")

    if zs_acc is not None and fs_acc is not None:
        delta = (fs_acc - zs_acc) * 100
        print(f"\n  Δ RAG-similarity vs Zero-shot: {delta:+.1f} pp")
    if zs_acc is not None and bal_acc is not None:
        delta = (bal_acc - zs_acc) * 100
        print(f"  Δ RAG-balanced  vs Zero-shot: {delta:+.1f} pp")
    if fs_acc is not None and bal_acc is not None:
        delta = (bal_acc - fs_acc) * 100
        print(f"  Δ Balanced vs Similarity:     {delta:+.1f} pp")
    print("=" * 70)

    # per-sample debug table when --limit is small
    if args.limit > 0 and args.limit <= 30:
        header = f"{'#':<4} {'True':<8}"
        cols = []
        if zs_y_pred is not None:
            header += f" {'ZS':<10} {'ZS-Reason':<45}"
            cols.append(("ZS", zs_y_pred, zs_y_reasons))
        if fs_y_pred is not None:
            header += f" {'FS':<10} {'FS-Reason':<45}"
            cols.append(("FS", fs_y_pred, fs_y_reasons))
        if bal_y_pred is not None:
            header += f" {'BAL':<10} {'BAL-Reason':<45}"
            cols.append(("BAL", bal_y_pred, bal_y_reasons))
        print(f"\n{header}")
        print("-" * len(header))
        for i, s in enumerate(test_samples):
            row = f"{i:<4} {s['label']:<8}"
            for _, preds, reasons in cols:
                p = preds[i]
                r = reasons[i]
                ok = "✅" if p == s["label"] else "❌"
                r_short = (r[:42] + "…") if len(r) > 45 else r
                row += f" {ok} {p:<6} {r_short:<45}"
            print(row)
        print("-" * len(header))

    # ── 8. Save per-sample results to JSON ───────────────────────────
    results = []
    for i, s in enumerate(test_samples):
        entry = {
            "index": i,
            "clause_text": s["text"],
            "true_label": s["label"],
        }
        if zs_y_pred is not None:
            entry["zero_shot"] = {
                "predicted": zs_y_pred[i],
                "correct": zs_y_pred[i] == s["label"],
                "reason": zs_y_reasons[i],
                "user_impact": zs_y_impacts[i],
                "reasoning": zs_y_reasonings[i],
            }
        if fs_y_pred is not None:
            entry["rag_fewshot_similarity"] = {
                "predicted": fs_y_pred[i],
                "correct": fs_y_pred[i] == s["label"],
                "reason": fs_y_reasons[i],
                "user_impact": fs_y_impacts[i],
                "reasoning": fs_y_reasonings[i],
            }
        if bal_y_pred is not None:
            entry["rag_fewshot_balanced"] = {
                "predicted": bal_y_pred[i],
                "correct": bal_y_pred[i] == s["label"],
                "reason": bal_y_reasons[i],
                "user_impact": bal_y_impacts[i],
                "reasoning": bal_y_reasonings[i],
            }
        results.append(entry)

    summary = {
        "config": {"k": args.k, "limit": args.limit, "total_test": len(test_samples)},
        "accuracy": {},
    }
    if zs_acc is not None:
        summary["accuracy"]["zero_shot"] = round(zs_acc * 100, 1)
    if fs_acc is not None:
        summary["accuracy"]["rag_fewshot_similarity"] = round(fs_acc * 100, 1)
    if bal_acc is not None:
        summary["accuracy"]["rag_fewshot_balanced"] = round(bal_acc * 100, 1)

    # Compute deltas where both are available
    if zs_acc is not None and fs_acc is not None:
        summary["accuracy"]["delta_similarity_vs_zero"] = round((fs_acc - zs_acc) * 100, 1)
    if zs_acc is not None and bal_acc is not None:
        summary["accuracy"]["delta_balanced_vs_zero"] = round((bal_acc - zs_acc) * 100, 1)
    if fs_acc is not None and bal_acc is not None:
        summary["accuracy"]["delta_balanced_vs_similarity"] = round((bal_acc - fs_acc) * 100, 1)

    output_data = {"summary": summary, "results": results}
    with open(args.output, "w") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    print(f"\n📄 Per-sample results saved to: {args.output}")


if __name__ == "__main__":
    main()
