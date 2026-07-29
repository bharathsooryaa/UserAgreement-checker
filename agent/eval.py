"""Benchmark runner: BERT classifier on a class-balanced sample.

Usage:
    python -m agent.eval --n 50
    python -m agent.eval --n all
    python -m agent.eval --n 100 --seed 7

Samples equally from each label (balanced) so minority classes get fair
representation.  Writes each prediction to results/bert_predictions.jsonl
and a final metrics report to results/bert_benchmark_report.json.

BERT inference is local (no SML needed) so evaluation is fast and
sequential.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config  # noqa: E402
from agent.bert_classifier import BERTClassifier  # noqa: E402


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


def balanced_sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Sample n rows with equal representation from each label."""
    if n >= len(rows):
        rows = rows[:]
        random.Random(seed).shuffle(rows)
        return rows

    labels = config.LABELS
    by_label = {lbl: [] for lbl in labels}
    for row in rows:
        lbl = row["label"]
        if lbl in by_label:
            by_label[lbl].append(row)

    rng = random.Random(seed)
    for bucket in by_label.values():
        rng.shuffle(bucket)

    per_label = n // len(labels)
    remainder = n % len(labels)

    sample = []
    for lbl in labels:
        bucket = by_label[lbl]
        take = min(per_label, len(bucket))
        sample.extend(bucket[:take])
        by_label[lbl] = bucket[take:]

    remaining_slots = remainder
    for lbl in labels:
        if remaining_slots <= 0:
            break
        extra = by_label[lbl]
        if extra:
            take = min(remaining_slots, len(extra))
            sample.extend(extra[:take])
            remaining_slots -= take

    if len(sample) < n:
        all_remaining = []
        for lbl in labels:
            all_remaining.extend(by_label[lbl])
        rng.shuffle(all_remaining)
        sample.extend(all_remaining[: n - len(sample)])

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

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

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


def compute_confidence_stats(
    y_true: list[str], y_pred: list[str], confidences: list[dict[str, float]]
) -> dict:
    """Compute per-class mean confidence for correct vs incorrect predictions."""
    labels = config.LABELS
    stats: dict[str, dict] = {}
    for lbl in labels:
        correct_confs = []
        incorrect_confs = []
        for true, pred, conf in zip(y_true, y_pred, confidences):
            if true == lbl:
                if pred == lbl:
                    correct_confs.append(conf.get(lbl, 0))
                else:
                    incorrect_confs.append(conf.get(lbl, 0))

        def _mean(vals):
            return round(float(sum(vals) / len(vals)), 4) if vals else None

        stats[lbl] = {
            "mean_confidence_when_correct": _mean(correct_confs),
            "mean_confidence_when_incorrect": _mean(incorrect_confs),
            "n_correct": len(correct_confs),
            "n_incorrect": len(incorrect_confs),
        }
    return stats


def run_benchmark(n, seed, out_predictions_path, out_report_path):
    rows = load_eval_rows()
    if n == "all":
        sample = rows[:]
        random.Random(seed).shuffle(sample)
    else:
        sample = balanced_sample(rows, int(n), seed)

    print(f"\nEvaluating {len(sample)} clauses (of {len(rows)} available) with BERT")

    print("Loading BERT classifier...")
    clf = BERTClassifier()
    print("BERT model loaded OK.\n")

    y_true: list[str] = []
    y_pred: list[str] = []
    confidences: list[dict[str, float]] = []
    latencies: list[float] = []

    out_predictions_path.parent.mkdir(parents=True, exist_ok=True)

    from tqdm import tqdm

    with out_predictions_path.open("w", encoding="utf-8") as out_f:
        for row in tqdm(sample, desc="Classifying"):
            clause = row["text"]
            true_label = row["label"]

            t0 = time.monotonic()
            pred_label, confidence = clf.classify(clause)
            latency = time.monotonic() - t0

            y_true.append(true_label)
            y_pred.append(pred_label)
            confidences.append(confidence)
            latencies.append(latency)

            out_f.write(
                json.dumps(
                    {
                        "clause": clause,
                        "true_label": true_label,
                        "predicted_label": pred_label,
                        "confidence": confidence,
                        "latency_s": round(latency, 3),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    metrics = compute_metrics(y_true, y_pred)
    conf_stats = compute_confidence_stats(y_true, y_pred, confidences)
    mean_latency = round(sum(latencies) / len(latencies), 4) if latencies else None

    report = {
        "n_sampled": len(sample),
        "seed": seed,
        "timestamp": time.time(),
        "classifier": "BERT",
        **metrics,
        "confidence_calibration": conf_stats,
        "mean_latency_s": mean_latency,
    }

    out_report_path.parent.mkdir(parents=True, exist_ok=True)
    with out_report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print_report(report)
    print(f"\nRaw predictions -> {out_predictions_path}")
    print(f"Report          -> {out_report_path}")
    return report


def print_report(report: dict) -> None:
    print(f"\n{'='*70}")
    print(f"BERT BENCHMARK REPORT  (n={report['n_sampled']}, seed={report['seed']})")
    print(f"{'='*70}")
    print(f"accuracy: {report['accuracy']}   macro_f1: {report['macro_f1']}   "
          f"mean_latency_s: {report['mean_latency_s']}")

    print("\nPer-class metrics:")
    for label, stats in report["per_class"].items():
        print(f"  {label:<22s} precision={stats['precision']:<6} "
              f"recall={stats['recall']:<6} f1={stats['f1']:<6} "
              f"support={stats['support']}")

    print("\nConfusion matrix:")
    cm = report["confusion_matrix"]
    header = " " * 20 + "".join(f"{lbl:>12s}" for lbl in cm["labels"])
    print(header)
    for i, row in enumerate(cm["matrix"]):
        cells = "".join(f"{v:>12d}" for v in row)
        print(f"  {cm['labels'][i]:<18s}{cells}")

    print("\nConfidence calibration (mean confidence):")
    for lbl, stats in report.get("confidence_calibration", {}).items():
        c = stats["mean_confidence_when_correct"]
        i = stats["mean_confidence_when_incorrect"]
        c_str = f"{c:.3f}" if c is not None else "N/A"
        i_str = f"{i:.3f}" if i is not None else "N/A"
        print(f"  {lbl:<22s} correct={c_str}  incorrect={i_str}  "
              f"(n_correct={stats['n_correct']}, n_incorrect={stats['n_incorrect']})")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--n", default=str(config.DEFAULT_EVAL_N),
        help="Number of clauses to sample (stratified by label), or 'all'.",
    )
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    parser.add_argument("--out-predictions", type=Path, default=config.BERT_PREDICTIONS_PATH)
    parser.add_argument("--out-report", type=Path, default=config.BERT_BENCHMARK_REPORT_PATH)
    args = parser.parse_args()

    n = "all" if str(args.n).lower() == "all" else args.n

    run_benchmark(
        n=n,
        seed=args.seed,
        out_predictions_path=args.out_predictions,
        out_report_path=args.out_report,
    )


if __name__ == "__main__":
    main()
