"""Download CodeHima/TOS_Dataset, normalize it, and split it into:

- ``rag_pool.jsonl``: the ``train`` split, used only as the few-shot
  retrieval pool (embedded into ChromaDB by rag/store.py).
- ``eval.jsonl``: ``validation`` + ``test``, used only for benchmarking.

The two files are guaranteed disjoint by construction (they come from the
dataset's own non-overlapping splits), but we still verify there is no
duplicate clause text leaking across them, since a handful of near-identical
boilerplate clauses recur across different source documents.

Also computes and prints basic corpus stats (label distribution, clause
length) so we understand the data before building anything on top of it,
without dumping full clause text into the terminal.
"""

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config  # noqa: E402


def normalize_label(raw: str) -> str:
    return raw.strip().lower().replace(" ", "_").replace("-", "_")


def load_split(ds, split: str) -> list[dict]:
    rows = []
    for row in ds[split]:
        label = normalize_label(row["unfairness_level"])
        if label not in config.LABELS:
            raise ValueError(
                f"Unexpected label {label!r} in split {split!r} "
                f"(expected one of {config.LABELS})"
            )
        text = row["sentence"].strip()
        if text:
            rows.append({"text": text, "label": label})
    return rows


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize(rows: list[dict], name: str) -> dict:
    labels = Counter(r["label"] for r in rows)
    lengths = [len(r["text"]) for r in rows]
    word_counts = [len(r["text"].split()) for r in rows]
    stats = {
        "name": name,
        "n": len(rows),
        "label_counts": dict(labels),
        "label_pct": {k: round(100 * v / len(rows), 1) for k, v in labels.items()},
        "char_len": {
            "min": min(lengths),
            "max": max(lengths),
            "mean": round(statistics.mean(lengths), 1),
            "median": statistics.median(lengths),
        },
        "word_len": {
            "min": min(word_counts),
            "max": max(word_counts),
            "mean": round(statistics.mean(word_counts), 1),
            "median": statistics.median(word_counts),
        },
    }
    return stats


def print_stats(stats: dict) -> None:
    print(f"\n=== {stats['name']} ===")
    print(f"n = {stats['n']}")
    print("label counts:", stats["label_counts"])
    print("label pct:   ", stats["label_pct"])
    print(
        f"char length  min={stats['char_len']['min']} max={stats['char_len']['max']} "
        f"mean={stats['char_len']['mean']} median={stats['char_len']['median']}"
    )
    print(
        f"word length  min={stats['word_len']['min']} max={stats['word_len']['max']} "
        f"mean={stats['word_len']['mean']} median={stats['word_len']['median']}"
    )


def main() -> None:
    from datasets import load_dataset

    print(f"Loading {config.HF_DATASET_NAME} from Hugging Face...")
    ds = load_dataset(config.HF_DATASET_NAME)

    train_rows = load_split(ds, "train")
    val_rows = load_split(ds, "validation")
    test_rows = load_split(ds, "test")
    eval_rows = val_rows + test_rows

    # Disjointness check: no exact clause text should appear in both the
    # RAG pool and the evaluation set.
    train_texts = {r["text"] for r in train_rows}
    eval_texts = {r["text"] for r in eval_rows}
    overlap = train_texts & eval_texts
    if overlap:
        print(
            f"WARNING: {len(overlap)} clause(s) appear in both train and "
            f"eval sets. Example: {next(iter(overlap))[:80]!r}"
        )
    else:
        print("OK: no exact-text overlap between RAG pool and eval set.")

    write_jsonl(train_rows, config.RAG_POOL_PATH)
    write_jsonl(eval_rows, config.EVAL_PATH)
    print(f"\nWrote {len(train_rows)} rows -> {config.RAG_POOL_PATH}")
    print(f"Wrote {len(eval_rows)} rows -> {config.EVAL_PATH}")

    all_stats = {
        "train_rag_pool": summarize(train_rows, "train (RAG pool)"),
        "validation": summarize(val_rows, "validation"),
        "test": summarize(test_rows, "test"),
        "eval_combined": summarize(eval_rows, "validation + test (eval set)"),
    }
    for s in all_stats.values():
        print_stats(s)

    config.DATASET_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with config.DATASET_STATS_PATH.open("w", encoding="utf-8") as f:
        json.dump(all_stats, f, indent=2)
    print(f"\nSaved stats -> {config.DATASET_STATS_PATH}")


if __name__ == "__main__":
    main()
