"""BERT-based TOS clause classifier.

Loads a fine-tuned BERT model saved by train_bert.py and provides a
``classify(clause)`` method that returns the predicted label and per-class
confidence scores (softmax probabilities).

This replaces the LLM-based zero-shot/few-shot classifier for the actual
classification step while keeping the SML + RAG pipeline for generating
natural-language explanations.

Usage:
    from agent.bert_classifier import BERTClassifier
    clf = BERTClassifier()
    label, confidence = clf.classify("You agree to binding arbitration...")
"""

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
import config  # noqa: E402


class BERTClassifier:
    """Fine-tuned BERT for 3-way TOS fairness classification.

    Instantiate once and reuse — loading the model per query would be slow.
    """

    def __init__(self, model_path: Optional[str] = None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_path = model_path or config.BERT_MODEL_PATH

        # Distinguish Hugging Face Hub IDs (e.g. "user/repo") from local paths
        is_hub_id = "/" in model_path and not Path(model_path).exists()
        if not is_hub_id and not Path(model_path).exists():
            raise FileNotFoundError(
                f"No fine-tuned BERT model found at {model_path}. "
                "Set BERT_MODEL_PATH in .env to a Hugging Face Hub repo "
                "(e.g. bsooryaa/Bertclass) or a local directory."
            )

        self._device = torch.device(
            config.BERT_DEVICE if torch.cuda.is_available() else "cpu"
        )
        self._model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self._model.to(self._device)
        self._model.eval()
        self._tokenizer = AutoTokenizer.from_pretrained(model_path)
        self._id2label = self._model.config.id2label

    def classify(self, clause: str) -> tuple[str, dict[str, float]]:
        """Classify a single clause.

        Returns:
            (predicted_label, confidence_dict)
            confidence_dict maps each label to its softmax probability [0, 1].
        """
        inputs = self._tokenizer(
            clause,
            truncation=True,
            padding=True,
            max_length=config.BERT_MAX_LENGTH,
            return_tensors="pt",
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs)
            logits = outputs.logits[0].cpu().numpy()

        # Softmax for confidence scores
        probs = np.exp(logits) / np.sum(np.exp(logits))
        pred_idx = int(np.argmax(probs))
        predicted_label = self._id2label[pred_idx]

        confidence = {
            self._id2label[i]: round(float(probs[i]), 4)
            for i in range(len(probs))
        }

        return predicted_label, confidence
