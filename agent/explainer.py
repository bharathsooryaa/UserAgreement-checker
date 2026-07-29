"""SML-based explanation generator for BERT classifications.

Takes the BERT classifier's output (label + per-class confidence scores)
and retrieved RAG examples, then uses a small language model (LM Studio)
to generate a natural-language explanation that justifies the classification.

This replaces the old SML-based classification pipeline — the SML is now
purely an explainer, not a classifier.

Usage:
    from agent.explainer import ExplanationGenerator
    explainer = ExplanationGenerator()
    explanation = explainer.explain(clause, bert_label, bert_confidence, rag_examples)
"""

import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))
import config  # noqa: E402
from agent.prompts import build_explanation_messages  # noqa: E402

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)


@dataclass
class ExplanationResult:
    label: str
    confidence: dict[str, float]
    explanation: str
    examples_used: list = field(default_factory=list)
    latency_s: float = 0.0


def _strip_think(text: str) -> str:
    """Remove <think>...</think> blocks from LLM output.

    Reasoning models like Qwen3 often wrap their entire response in think
    blocks.  This function first tries stripping blocks; if that leaves
    nothing useful, it extracts the content *inside* the think block instead.
    """
    stripped = _THINK_BLOCK_RE.sub("", text).strip()
    if stripped:
        return stripped

    # The entire response was inside think tags — extract the inner content
    inner = _THINK_TAG_RE.sub("", text).strip()
    return inner


def _get_llm(temperature: float = None, max_tokens: int = None):
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        base_url=config.LMSTUDIO_BASE_URL,
        api_key=config.LMSTUDIO_API_KEY,
        model=config.LMSTUDIO_MODEL,
        temperature=temperature if temperature is not None else config.EXPLANATION_TEMPERATURE,
        max_tokens=max_tokens if max_tokens is not None else config.EXPLANATION_MAX_TOKENS,
        timeout=config.LLM_REQUEST_TIMEOUT,
    )


class ExplanationGenerator:
    """Generate natural-language explanations for BERT classifications.

    Uses the SML (via LM Studio) with RAG-retrieved examples as context
    to produce a concise, evidence-based justification.
    """

    def __init__(self, llm=None):
        self._llm = llm or _get_llm()

    def explain(
        self,
        clause: str,
        predicted_label: str,
        confidence: dict[str, float],
        examples: list,
    ) -> ExplanationResult:
        """Generate an explanation for a BERT classification.

        Args:
            clause: The TOS clause text.
            predicted_label: The label BERT assigned.
            confidence: Per-class softmax probabilities from BERT.
            examples: List of ``RetrievedExample`` from the RAG retriever.

        Returns:
            ExplanationResult with the generated explanation text.
        """
        messages = build_explanation_messages(
            clause=clause,
            predicted_label=predicted_label,
            confidence=confidence,
            examples=examples,
        )

        start = time.monotonic()
        response = self._llm.invoke(messages)
        latency = time.monotonic() - start

        raw = response.content or ""

        # Qwen3 in LM Studio's "reasoning" mode puts the output in
        # `reasoning_content` while `content` stays empty.
        if not raw.strip():
            raw = getattr(response, "reasoning_content", "") or ""

        explanation = _strip_think(raw)

        # If we still got nothing useful, use whatever raw text we have
        if not explanation and raw.strip():
            explanation = raw.strip()

        return ExplanationResult(
            label=predicted_label,
            confidence=confidence,
            explanation=explanation,
            examples_used=examples,
            latency_s=latency,
        )


def check_connection() -> tuple[bool, str]:
    """Verify LM Studio is reachable.  Returns (ok, message)."""
    try:
        llm = _get_llm()
        llm.invoke("ping")
        return True, "LM Studio connection OK."
    except Exception as exc:
        return False, f"LM Studio unreachable: {exc}"
