"""LangChain-based classifier that talks to a local LM Studio server.

Provides two classification modes:

- ``classify_zero_shot(clause)``
- ``classify_few_shot(clause, retriever=None, examples=None, k=...)``

Both return a ``ClassificationResult`` with the parsed label, the model's
stated reason, and the raw response text for debugging.

A small local model will not always emit clean JSON, so parsing falls back
through several strategies before giving up, and every fallback is recorded
in ``ClassificationResult.parse_method`` so the eval report can surface the
parse-failure rate per mode rather than silently treating a bad parse as a
correct/incorrect guess.
"""

import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))
import config  # noqa: E402
from agent.prompts import (  # noqa: E402
    build_few_shot_messages,
    build_summarization_messages,
    build_summary_aware_messages,
    build_zero_shot_messages,
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_JSON_OBJECT_RE = re.compile(r"\{.*?\}", re.DOTALL)


@dataclass
class ClassificationResult:
    label: Optional[str]
    reason: Optional[str]
    raw: str
    parse_method: str  # "json" | "code_fence" | "regex_object" | "substring" | "failed"
    latency_s: float = 0.0
    examples_used: list = field(default_factory=list)


def _strip_think(text: str) -> str:
    return _THINK_BLOCK_RE.sub("", text).strip()


def _try_json_loads(text: str):
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and "label" in obj:
            return obj
    except (json.JSONDecodeError, TypeError):
        pass
    return None


def parse_response(raw: str) -> tuple[Optional[str], Optional[str], str]:
    """Parse a raw LLM response into (label, reason, parse_method).

    Ladder, cheapest/most-precise first:
      1. strip <think> blocks, then json.loads directly
      2. extract a ```json fenced block and json.loads that
      3. regex the first {...} object out of the text and json.loads that
      4. substring-scan for any of the three exact label strings
      5. give up -> (None, None, "failed")
    """
    cleaned = _strip_think(raw)

    obj = _try_json_loads(cleaned)
    if obj is not None:
        label = str(obj.get("label", "")).strip().lower()
        if label in config.LABELS:
            return label, obj.get("reason"), "json"

    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match:
        obj = _try_json_loads(fence_match.group(1).strip())
        if obj is not None:
            label = str(obj.get("label", "")).strip().lower()
            if label in config.LABELS:
                return label, obj.get("reason"), "code_fence"

    obj_match = _JSON_OBJECT_RE.search(cleaned)
    if obj_match:
        obj = _try_json_loads(obj_match.group(0))
        if obj is not None:
            label = str(obj.get("label", "")).strip().lower()
            if label in config.LABELS:
                return label, obj.get("reason"), "regex_object"

    lowered = cleaned.lower()
    # Check most-specific labels first since "clearly_fair" and
    # "clearly_unfair" both contain "fair"-ish substrings only at word
    # boundaries, but "unfair" labels should not accidentally match "fair".
    for label in ("potentially_unfair", "clearly_unfair", "clearly_fair"):
        if label in lowered or label.replace("_", " ") in lowered:
            return label, None, "substring"

    return None, None, "failed"


def _get_llm():
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        base_url=config.LMSTUDIO_BASE_URL,
        api_key=config.LMSTUDIO_API_KEY,
        model=config.LMSTUDIO_MODEL,
        temperature=config.LLM_TEMPERATURE,
        max_tokens=config.LLM_MAX_TOKENS,
        timeout=config.LLM_REQUEST_TIMEOUT,
    )


class TOSClassifier:
    def __init__(self, llm=None):
        self._llm = llm or _get_llm()

    def _invoke(self, messages: list[dict]) -> tuple[str, float]:
        start = time.monotonic()
        response = self._llm.invoke(messages)
        latency = time.monotonic() - start
        return response.content, latency

    def classify_zero_shot(self, clause: str) -> ClassificationResult:
        messages = build_zero_shot_messages(clause)
        raw, latency = self._invoke(messages)
        label, reason, method = parse_response(raw)
        return ClassificationResult(
            label=label, reason=reason, raw=raw, parse_method=method, latency_s=latency
        )

    def _summarize_examples(self, examples: list) -> tuple[dict[str, str], float]:
        """Run the summarization agent over retrieved examples.

        Returns (summary_dict, latency_s).  Summary is empty dict on failure.
        """
        import json

        messages = build_summarization_messages(examples)
        raw, latency = self._invoke(messages)

        cleaned = _strip_think(raw)
        obj = _try_json_loads(cleaned)
        if obj and all(k in obj for k in config.LABELS):
            return {k: str(obj[k]) for k in config.LABELS}, latency

        # Fallback: try code-fence extraction
        fence_match = _CODE_FENCE_RE.search(cleaned)
        if fence_match:
            obj = _try_json_loads(fence_match.group(1).strip())
            if obj and all(k in obj for k in config.LABELS):
                return {k: str(obj[k]) for k in config.LABELS}, latency

        return {}, latency

    def classify_few_shot(
        self,
        clause: str,
        retriever=None,
        examples: Optional[list] = None,
        k: int = config.DEFAULT_K,
    ) -> ClassificationResult:
        """Classify using a two-step summarization-then-classify pipeline.

        1. Retrieve stratified examples via the retriever.
        2. Summarization agent: distill those examples into per-label patterns.
        3. Classification agent: classify using the distilled patterns.

        Falls back gracefully: if the summarization agent produces nothing,
        the classifier runs zero-shot.
        """
        if examples is None:
            if retriever is None:
                raise ValueError("Provide either `retriever` or `examples`.")
            examples = retriever.retrieve_stratified(clause, k=k)

        # Step 1: Summarization agent
        summary, summarize_latency = self._summarize_examples(examples)

        # Step 2: Classification — use summary if available, else zero-shot
        if summary:
            messages = build_summary_aware_messages(clause, summary)
        else:
            messages = build_zero_shot_messages(clause)

        raw, latency = self._invoke(messages)
        label, reason, method = parse_response(raw)

        return ClassificationResult(
            label=label,
            reason=reason,
            raw=raw,
            parse_method=method,
            latency_s=summarize_latency + latency,
            examples_used=examples,
        )


def check_connection() -> tuple[bool, str]:
    """Ping LM Studio and confirm the configured model responds.

    Returns (ok, message).
    """
    try:
        llm = _get_llm()
        response = llm.invoke(
            [{"role": "user", "content": "Reply with the single word: ok"}]
        )
        return True, f"Connected to LM Studio at {config.LMSTUDIO_BASE_URL}. Response: {response.content!r}"
    except Exception as e:  # noqa: BLE001 - want to surface any connection error to the user
        return False, (
            f"Could not reach LM Studio at {config.LMSTUDIO_BASE_URL} "
            f"with model {config.LMSTUDIO_MODEL!r}.\n"
            f"Make sure LM Studio's local server is running and the model is loaded.\n"
            f"Error: {e}"
        )


if __name__ == "__main__":
    ok, message = check_connection()
    print(message)
    sys.exit(0 if ok else 1)
