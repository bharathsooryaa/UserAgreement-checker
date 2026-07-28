"""Benchmark runner: zero-shot vs few-shot on a label-stratified sample.

Usage:
    python -m agent.eval --n 50
    python -m agent.eval --n all
    python -m agent.eval --n 100 --mode few_shot
    python -m agent.eval --n 100 --k 3
    python -m agent.eval --n 100 --seed 7

Writes each prediction to results/raw_predictions.jsonl as it completes (so
an interrupted run keeps its partial output) and a final side-by-side
metrics report to results/benchmark_report.json.
"""

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config  # noqa: E402
from agent.classifier import TOSClassifier, check_connection  # noqa: E402
from rag.retriever import Retriever  # noqa: E402


def load_eval_rows() -> list[dict]:
    if not config.EVAL_PATH.exists():
        raise FileNotFoundError(
            f"{config.EVAL_PATH} not found. Run `python -m data.download` first."
        )
    rows = []
    with config.EVAL_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def stratified_sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Sample n rows preserving each label's proportion of the full set.

    If n >= len(rows), returns all rows (shuffled) rather than raising.
    """
    if n >= len(rows):
        rows = rows[:]
        random.Random(seed).shuffle(rows)
        return rows

    by_label = defaultdict(list)
    for row in rows:
        by_label[row["label"]].append(row)

    rng = random.Random(seed)
    for bucket in by_label.values():
        rng.shuffle(bucket)

    total = len(rows)
    sample = []
    for label, bucket in by_label.items():
        take = max(1, round(n * len(bucket) / total))
        sample.extend(bucket[:take])

    rng.shuffle(sample)
    return sample[:n]


def compute_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
    )

    labels = config.LABELS
    # Predictions that failed to parse (None) are scored as always-wrong by
    # mapping them to a sentinel that can't match any true label.
    y_pred_scored = [p if p in labels else "__unparsed__" for p in y_pred]

    accuracy = accuracy_score(y_true, y_pred_scored)
    macro_f1 = f1_score(y_true, y_pred_scored, labels=labels, average="macro", zero_division=0)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred_scored, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred_scored, labels=labels)

    per_class = {
        label: {
            "precision": round(float(precision[i]), 3),
            "recall": round(float(recall[i]), 3),
            "f1": round(float(f1[i]), 3),
            "support": int(support[i]),
        }
        for i, label in enumerate(labels)
    }

    return {
        "accuracy": round(float(accuracy), 3),
        "macro_f1": round(float(macro_f1), 3),
        "per_class": per_class,
        "confusion_matrix": {"labels": labels, "matrix": cm.tolist()},
    }


def run_benchmark(n, modes, k, seed, out_predictions_path, out_report_path):
    ok, message = check_connection()
    print(message)
    if not ok:
        print("\nAborting: cannot reach LM Studio.")
        sys.exit(1)

    rows = load_eval_rows()
    if n == "all":
        sample = rows[:]
        random.Random(seed).shuffle(sample)
    else:
        sample = stratified_sample(rows, int(n), seed)

    print(f"\nEvaluating {len(sample)} clauses (of {len(rows)} available) on modes: {modes}")

    classifier = TOSClassifier()
    retriever = Retriever() if "few_shot" in modes else None

    out_predictions_path.parent.mkdir(parents=True, exist_ok=True)
    results = {mode: {"y_true": [], "y_pred": [], "latencies": [], "parse_methods": defaultdict(int)}
               for mode in modes}

    from tqdm import tqdm

    with out_predictions_path.open("w", encoding="utf-8") as out_f:
        for row in tqdm(sample, desc="Classifying"):
            clause, true_label = row["text"], row["label"]

            for mode in modes:
                if mode == "zero_shot":
                    result = classifier.classify_zero_shot(clause)
                else:
                    result = classifier.classify_few_shot(clause, retriever=retriever, k=k)

                results[mode]["y_true"].append(true_label)
                results[mode]["y_pred"].append(result.label)
                results[mode]["latencies"].append(result.latency_s)
                results[mode]["parse_methods"][result.parse_method] += 1

                out_f.write(
                    json.dumps(
                        {
                            "mode": mode,
                            "clause": clause,
                            "true_label": true_label,
                            "predicted_label": result.label,
                            "reason": result.reason,
                            "parse_method": result.parse_method,
                            "latency_s": round(result.latency_s, 3),
                            "raw": result.raw,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                out_f.flush()

    report = {"n_sampled": len(sample), "k": k, "seed": seed, "timestamp": time.time(), "modes": {}}
    for mode in modes:
        r = results[mode]
        metrics = compute_metrics(r["y_true"], r["y_pred"])
        n_parsed = sum(v for m, v in r["parse_methods"].items() if m != "failed")
        report["modes"][mode] = {
            **metrics,
            "parse_failure_rate": round(1 - n_parsed / len(r["y_pred"]), 3) if r["y_pred"] else None,
            "parse_method_counts": dict(r["parse_methods"]),
            "mean_latency_s": round(sum(r["latencies"]) / len(r["latencies"]), 3) if r["latencies"] else None,
        }

    out_report_path.parent.mkdir(parents=True, exist_ok=True)
    with out_report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print_report(report)
    print(f"\nRaw predictions -> {out_predictions_path}")
    print(f"Report          -> {out_report_path}")
    return report


def print_report(report: dict) -> None:
    print(f"\n{'='*70}\nBENCHMARK REPORT  (n={report['n_sampled']}, k={report['k']}, seed={report['seed']})\n{'='*70}")
    for mode, m in report["modes"].items():
        print(f"\n--- {mode} ---")
        print(f"accuracy: {m['accuracy']}   macro_f1: {m['macro_f1']}   "
              f"parse_failure_rate: {m['parse_failure_rate']}   "
              f"mean_latency_s: {m['mean_latency_s']}")
        for label, stats in m["per_class"].items():
            print(f"  {label:<20} precision={stats['precision']:<6} recall={stats['recall']:<6} "
                  f"f1={stats['f1']:<6} support={stats['support']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", default=str(config.DEFAULT_EVAL_N),
                         help="Number of clauses to sample (stratified by label), or 'all'.")
    parser.add_argument("--mode", choices=["zero_shot", "few_shot", "both"], default="both",
                         help="Which mode(s) to run.")
    parser.add_argument("--k", type=int, default=config.DEFAULT_K, help="Few-shot example count.")
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    parser.add_argument("--out-predictions", type=Path, default=config.RAW_PREDICTIONS_PATH)
    parser.add_argument("--out-report", type=Path, default=config.BENCHMARK_REPORT_PATH)
    args = parser.parse_args()

    modes = ["zero_shot", "few_shot"] if args.mode == "both" else [args.mode]
    n = "all" if str(args.n).lower() == "all" else args.n

    run_benchmark(
        n=n,
        modes=modes,
        k=args.k,
        seed=args.seed,
        out_predictions_path=args.out_predictions,
        out_report_path=args.out_report,
    )


if __name__ == "__main__":
    main()
