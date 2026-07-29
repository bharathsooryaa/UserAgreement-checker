"""Fine-tune a BERT model on the TOS clause fairness dataset.

Uses the train split (rag_pool.jsonl) for training with an internal
90/10 train/val split.  The resulting model is saved to models/bert_tos/
and loaded later by BERTClassifier for fast, local inference.

Class imbalance is handled via inverse-frequency class weights in the
loss function (81% clearly_fair vs 10%/9% minority classes).

Usage:
    python -m agent.train_bert
    python -m agent.train_bert --epochs 3 --batch-size 32
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).parent.parent))
import config  # noqa: E402


def load_data(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _compute_class_weights(train_labels: list[int], num_classes: int) -> torch.Tensor:
    """Compute inverse-frequency class weights for imbalanced training.

    weight[c] = total_samples / (num_classes * count_of_class_c)

    Minority classes get higher weight so the model penalizes mistakes
    on them more heavily.
    """
    counts = Counter(train_labels)
    total = len(train_labels)
    weights = []
    for c in range(num_classes):
        count = counts.get(c, 1)
        weights.append(total / (num_classes * count))
    return torch.tensor(weights, dtype=torch.float)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=config.BERT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BERT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.BERT_LEARNING_RATE)
    parser.add_argument("--model-name", default=config.BERT_MODEL_NAME)
    parser.add_argument("--output-dir", default=str(Path(__file__).parent.parent / "models" / "bert_tos"))
    parser.add_argument("--device", default=config.BERT_DEVICE)
    args = parser.parse_args()

    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )
    from datasets import Dataset, DatasetDict

    # ------------------------------------------------------------------
    # WeightedTrainer: applies class weights to CrossEntropyLoss
    # ------------------------------------------------------------------
    class WeightedTrainer(Trainer):
        """Trainer subclass that applies class weights to CrossEntropyLoss."""

        def __init__(self, class_weights: torch.Tensor, *a, **kw):
            super().__init__(*a, **kw)
            self._class_weights = class_weights

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            loss_fn = torch.nn.CrossEntropyLoss(
                weight=self._class_weights.to(logits.device)
            )
            loss = loss_fn(
                logits.view(-1, self.model.config.num_labels), labels.view(-1)
            )
            return (loss, outputs) if return_outputs else loss

    # --- Load data -----------------------------------------------------------
    if not config.RAG_POOL_PATH.exists():
        raise FileNotFoundError(
            f"{config.RAG_POOL_PATH} not found. Run data/download.py first."
        )

    rows = load_data(config.RAG_POOL_PATH)
    print(f"Loaded {len(rows)} clauses from {config.RAG_POOL_PATH}")

    # Map string labels to ints
    label2id = {lbl: i for i, lbl in enumerate(config.LABELS)}
    id2label = {i: lbl for lbl, i in label2id.items()}

    texts = [r["text"] for r in rows]
    labels = [label2id[r["label"]] for r in rows]

    # --- Tokenize ------------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            padding=False,
            max_length=config.BERT_MAX_LENGTH,
        )

    ds = Dataset.from_dict({"text": texts, "label": labels})
    ds = ds.map(tokenize_fn, batched=True)
    ds = ds.train_test_split(test_size=0.1, seed=config.DEFAULT_SEED)

    dataset = DatasetDict({"train": ds["train"], "validation": ds["test"]})
    print(f"Train: {len(dataset['train'])}  Validation: {len(dataset['validation'])}")

    # --- Compute class weights from training split ---------------------------
    train_labels = dataset["train"]["label"]
    class_weights = _compute_class_weights(train_labels, len(config.LABELS))
    for i, lbl in enumerate(config.LABELS):
        print(f"  class weight [{lbl}]: {class_weights[i]:.4f}")

    # --- Model ---------------------------------------------------------------
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(config.LABELS),
        id2label=id2label,
        label2id=label2id,
    )

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU.")
        device = "cpu"
    model.to(device)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        acc = accuracy_score(labels, preds)
        f1_macro = f1_score(labels, preds, average="macro", zero_division=0)
        return {"accuracy": acc, "macro_f1": f1_macro}

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        logging_steps=50,
        report_to="none",
        no_cuda=(device == "cpu"),
    )

    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print(f"\nTraining on device: {device}")
    print(f"Epochs: {args.epochs}  Batch size: {args.batch_size}  LR: {args.lr}\n")

    trainer.train()

    # --- Evaluate on validation set ------------------------------------------
    eval_results = trainer.evaluate()
    print(f"\nValidation results: {eval_results}")

    # --- Save model ----------------------------------------------------------
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"\nModel saved to {args.output_dir}")


if __name__ == "__main__":
    main()
