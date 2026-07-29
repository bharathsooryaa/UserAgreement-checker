"""Interactive CLI for classifying a single TOS clause using BERT + SML explanation.

Usage:
    python run.py                                  # REPL: paste clauses
    python run.py --clause "You agree to..."        # one-shot
    python run.py --clause "..." --k 5              # override RAG example count
    python run.py --clause "..." --no-explanation    # BERT-only, skip SML

Pipeline:
    1. BERT (fine-tuned) → classification label + per-class confidence scores
    2. RAG retriever → top-k similar labeled clauses from the training pool
    3. SML (LM Studio) → natural-language explanation grounded in BERT output
       and RAG examples
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import config  # noqa: E402
from agent.bert_classifier import BERTClassifier  # noqa: E402
from agent.explainer import ExplanationGenerator, check_connection  # noqa: E402
from rag.retriever import Retriever  # noqa: E402


def print_result(
    clause: str,
    label: str,
    confidence: dict[str, float],
    explanation: str,
    examples: list,
    bert_latency: float,
    sml_latency: float,
) -> None:
    max_label = max(confidence, key=confidence.get)

    print(f"\n{'='*70}")
    print(f'Clause: "{clause}"')
    print(f"\n  BERT Classification: {label}  (latency: {bert_latency:.3f}s)")

    print("\n  Confidence scores:")
    for lbl in config.LABELS:
        marker = " ◀ predicted" if lbl == max_label else ""
        pct = confidence[lbl] * 100
        bar_filled = int(round(confidence[lbl] * 30))
        bar = "\u2588" * bar_filled + "\u2591" * (30 - bar_filled)
        print(f"    {lbl:22s} {bar} {pct:5.1f}%{marker}")

    if explanation:
        print(f"\n  Explanation (SML, latency: {sml_latency:.3f}s):")
        print(f"  {'─'*60}")
        words = explanation.split()
        line = "  "
        for w in words:
            if len(line) + len(w) > 70:
                print(line.rstrip())
                line = "  " + w + " "
            else:
                line += w + " "
        if line.strip():
            print(line.rstrip())

    if examples:
        print(f"\n  Retrieved examples used for explanation:")
        for i, ex in enumerate(examples, 1):
            preview = ex.text if len(ex.text) <= 100 else ex.text[:97] + "..."
            print(f"    [{i}] [{ex.label}] (d={ex.score:.3f}) {preview}")

    print(f"{'='*70}\n")


def classify_and_explain(
    bert: BERTClassifier,
    retriever,
    explainer,
    clause: str,
    k: int,
    use_explanation: bool,
) -> None:
    # Step 1: BERT classification
    t0 = time.monotonic()
    label, confidence = bert.classify(clause)
    bert_latency = time.monotonic() - t0

    # Step 2: RAG retrieval
    examples = retriever.retrieve_stratified(clause, k=k) if use_explanation else []

    # Step 3: SML explanation
    if use_explanation:
        result = explainer.explain(clause, label, confidence, examples)
        explanation = result.explanation
        sml_latency = result.latency_s
    else:
        explanation = ""
        sml_latency = 0.0

    print_result(clause, label, confidence, explanation, examples, bert_latency, sml_latency)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--clause",
        help="Clause text to classify. If omitted, starts an interactive REPL.",
    )
    parser.add_argument(
        "--k", type=int, default=config.EXPLANATION_K,
        help="Number of RAG examples for explanation context.",
    )
    parser.add_argument(
        "--no-explanation", action="store_true",
        help="Skip SML explanation; BERT classification + confidence only.",
    )
    args = parser.parse_args()

    # --- Warm-up checks -------------------------------------------------------
    print("Loading BERT classifier...")
    try:
        bert = BERTClassifier()
        print("BERT model loaded OK.")
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    use_explanation = not args.no_explanation

    if use_explanation:
        print("Checking LM Studio connection...")
        ok, message = check_connection()
        print(message)
        if not ok:
            print(
                "\nLM Studio not reachable. Running BERT-only "
                "(use --no-explanation to suppress this message)."
            )
            use_explanation = False

    retriever = Retriever() if use_explanation else None
    explainer = ExplanationGenerator() if use_explanation else None

    # --- One-shot mode --------------------------------------------------------
    if args.clause:
        classify_and_explain(bert, retriever, explainer, args.clause, args.k, use_explanation)
        return

    # --- REPL mode ------------------------------------------------------------
    print("\nPaste a TOS clause and press Enter (Ctrl+C or empty line to quit).\n")
    while True:
        try:
            clause = input("clause> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if not clause:
            print("Bye.")
            break
        classify_and_explain(bert, retriever, explainer, clause, args.k, use_explanation)


if __name__ == "__main__":
    main()
