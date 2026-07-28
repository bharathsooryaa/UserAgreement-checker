"""Interactive CLI for classifying a single TOS clause.

Usage:
    python run.py                                  # REPL: paste clauses, get both modes
    python run.py --clause "You agree to..."       # one-shot
    python run.py --clause "..." --mode zero_shot   # single mode only
    python run.py --clause "..." --k 3              # override few-shot example count

By default shows zero-shot and few-shot side by side, plus the retrieved
neighbours used for few-shot (text, label, distance) so retrieval quality is
visible, not just the final verdict.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import config  # noqa: E402
from agent.classifier import ClassificationResult, TOSClassifier, check_connection  # noqa: E402
from rag.retriever import Retriever  # noqa: E402


def print_result(mode: str, result: ClassificationResult) -> None:
    print(f"\n[{mode}]")
    print(f"  label:  {result.label or '(unparsed)'}")
    print(f"  reason: {result.reason or '(none)'}")
    if result.parse_method != "json":
        print(f"  (parsed via fallback: {result.parse_method})")
    print(f"  latency: {result.latency_s:.2f}s")
    if result.examples_used:
        print(f"  retrieved examples (nearest last):")
        for ex in result.examples_used:
            preview = ex.text if len(ex.text) <= 100 else ex.text[:97] + "..."
            print(f"    - [{ex.label}] (distance={ex.score:.3f}) {preview}")


def classify_and_print(classifier: TOSClassifier, retriever, clause: str, mode: str, k: int) -> None:
    if mode in ("zero_shot", "both"):
        result = classifier.classify_zero_shot(clause)
        print_result("zero_shot", result)
    if mode in ("few_shot", "both"):
        result = classifier.classify_few_shot(clause, retriever=retriever, k=k)
        print_result("few_shot", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clause", help="Clause text to classify. If omitted, starts an interactive REPL.")
    parser.add_argument("--mode", choices=["zero_shot", "few_shot", "both"], default="both")
    parser.add_argument("--k", type=int, default=config.DEFAULT_K)
    args = parser.parse_args()

    print("Checking LM Studio connection...")
    ok, message = check_connection()
    print(message)
    if not ok:
        sys.exit(1)

    classifier = TOSClassifier()
    retriever = Retriever() if args.mode in ("few_shot", "both") else None

    if args.clause:
        classify_and_print(classifier, retriever, args.clause, args.mode, args.k)
        return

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
        classify_and_print(classifier, retriever, clause, args.mode, args.k)
        print()


if __name__ == "__main__":
    main()
