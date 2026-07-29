"""Prompt templates for zero-shot and few-shot TOS clause classification.

Three prompt builders:

- ``build_zero_shot_messages`` — classify with no examples
- ``build_summarization_messages`` — distill retrieved examples into per-label
  pattern descriptions (the "summarization agent")
- ``build_summary_aware_messages`` — classify using the distilled patterns
  instead of raw (noisy) examples

Qwen3 is a hybrid-reasoning model that emits a <think>...</think>
block; we let it reason naturally to improve borderline-case accuracy.
The classifier's parser strips any stray <think> block defensively
regardless.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config  # noqa: E402

SYSTEM_PROMPT = """You are a legal analyst classifying clauses from Terms of \
Service (ToS) documents by how fair they are to the end user (the consumer \
agreeing to the terms, not the company).

IMPORTANT: An openly declared, transparent policy is fair even if it is \
unfavorable to the user. For example, "no refunds after 30 days" is fair \
because the user knows exactly what they are agreeing to. Unfairness comes \
from being hidden, vague, or egregiously one-sided in ways a reasonable \
user would not expect.

Classify each clause into exactly one of these three labels:

- clearly_fair: The clause is transparent and upfront. The user can \
reasonably understand what they are agreeing to. This includes clearly \
stated restrictions, fees, termination policies, or obligations — as long \
as they are not hidden or deceptively vague. Being unfavorable does NOT \
make a clause unfair if it is openly declared.

- potentially_unfair: The clause is vague, ambiguous, or gives the company \
broad unreviewable discretion (e.g. "we may change these terms at any time \
without notice", "we reserve the right to terminate for any reason"). The \
user cannot predict how the clause will be applied.

- clearly_unfair: The clause is egregiously one-sided in a way no \
reasonable user would expect or consent to if they understood it (e.g. \
waiving fundamental legal rights, mandatory binding arbitration with \
class-action waiver buried in fine print, total liability disclaimers for \
the company's own negligence, forced venue in a distant jurisdiction).

Respond with ONLY a single JSON object, no other text, in exactly this form:
{"label": "<one of clearly_fair, potentially_unfair, clearly_unfair>", "reason": "<one sentence explaining why>"}"""


def _format_clause_block(clause: str) -> str:
    return f'Clause: "{clause}"\n\nRespond with the JSON object now.'


def build_zero_shot_messages(clause: str) -> list[dict]:
    """System + user message pair for zero-shot classification."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _format_clause_block(clause)},
    ]


def _truncate(text: str, max_chars: int = 200) -> str:
    """Truncate example text to fit within context window budget."""
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def build_few_shot_messages(clause: str, examples: list) -> list[dict]:
    """System + user message pair for few-shot classification.

    ``examples`` is a list of objects with ``.text`` and ``.label``
    attributes (e.g. ``rag.retriever.RetrievedExample``), ordered
    least-similar-first so the most similar example sits closest to the
    query clause in the prompt.
    """
    if not examples:
        return build_zero_shot_messages(clause)

    example_lines = []
    for ex in examples:
        example_lines.append(f'Clause: "{_truncate(ex.text)}"\nLabel: {ex.label}')
    examples_block = "\n\n".join(example_lines)

    user_content = (
        "Here are some example clauses with their correct fairness labels:\n\n"
        f"{examples_block}\n\n"
        "Now classify this new clause using the same labeling criteria:\n\n"
        f"{_format_clause_block(clause)}"
    )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


# ---------------------------------------------------------------------------
# Summarization agent — distills retrieved examples into per-label patterns
# ---------------------------------------------------------------------------

_SUMMARIZE_SYSTEM = """You are a legal analyst identifying patterns in Terms of \
Service clauses.

IMPORTANT: An openly declared, transparent policy (even if unfavorable) is \
"clearly_fair". Unfairness means the clause is vague, grants unreviewable \
discretion, or is egregiously one-sided in surprising ways.

You will be shown example clauses grouped by their fairness label. Based ONLY \
on these examples, describe what characterizes each label. Focus on concrete, \
actionable patterns.

Respond with ONLY a single JSON object, no other text:
{"clearly_fair": "<one sentence>", "potentially_unfair": "<one sentence>", "clearly_unfair": "<one sentence>"}"""


def build_summarization_messages(examples: list) -> list[dict]:
    """Build messages for the summarization agent.

    Groups retrieved examples by label and asks the LLM to identify patterns.
    """
    from collections import defaultdict

    by_label: dict[str, list[str]] = defaultdict(list)
    for ex in examples:
        by_label[ex.label].append(_truncate(ex.text, max_chars=150))

    blocks = []
    for label in config.LABELS:
        clauses = by_label.get(label, [])
        if not clauses:
            continue
        items = "\n".join(f'- "{c}"' for c in clauses)
        blocks.append(f"{label}:\n{items}")

    user_content = (
        "Here are TOS clauses retrieved as similar to a query, grouped by "
        "their fairness label:\n\n"
        + "\n\n".join(blocks)
        + "\n\nBased ONLY on these examples, summarize what distinguishes each label. "
        "Respond with the JSON object now."
    )

    return [
        {"role": "system", "content": _SUMMARIZE_SYSTEM},
        {"role": "user", "content": user_content},
    ]


# ---------------------------------------------------------------------------
# Summary-aware classification — uses distilled patterns, not raw examples
# ---------------------------------------------------------------------------

_SUMMARY_AWARE_SYSTEM = """You are a legal analyst classifying clauses from Terms of \
Service (ToS) documents by how fair they are to the end user (the consumer \
agreeing to the terms, not the company).

IMPORTANT: An openly declared, transparent policy is fair even if it is \
unfavorable. Unfairness comes from being vague, granting unreviewable \
discretion, or being egregiously one-sided in surprising ways.

You have analyzed similar clauses and identified these patterns:

{summary_block}

Use these patterns as guidance. Classify the given clause into exactly one of:

- clearly_fair: Transparent and upfront — the user can understand what they \
are agreeing to. Openly stated restrictions, fees, or termination policies \
are fair if clearly declared.

- potentially_unfair: Vague, ambiguous, or grants the company broad \
unreviewable discretion. The user cannot predict how it will be applied.

- clearly_unfair: Egregiously one-sided in ways no reasonable user would \
expect or consent to (waiving legal rights, mandatory arbitration with \
class-action waiver, total liability disclaimers).

Respond with ONLY a single JSON object, no other text, in exactly this form:
{"label": "<one of clearly_fair, potentially_unfair, clearly_unfair>", "reason": "<one sentence explaining why>"}"""


def build_summary_aware_messages(clause: str, summary: dict[str, str]) -> list[dict]:
    """Build messages that use distilled label patterns instead of raw examples.

    ``summary`` is a dict like ``{"clearly_fair": "...", "potentially_unfair":
    "...", "clearly_unfair": "..."}`` from the summarization agent.
    """
    lines = []
    for label in config.LABELS:
        text = summary.get(label, "No examples available.")
        lines.append(f"- {label}: {text}")
    summary_block = "\n".join(lines)

    system_content = _SUMMARY_AWARE_SYSTEM.format(summary_block=summary_block)

    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": _format_clause_block(clause)},
    ]


# ---------------------------------------------------------------------------
# Explanation generator — justifies BERT classification using RAG evidence
# ---------------------------------------------------------------------------

_EXPLANATION_SYSTEM = """You are a legal analyst explaining why a Terms of Service \
clause was classified with a particular fairness label.

A fine-tuned BERT classifier has already analyzed the clause and produced a \
label with confidence scores. Your job is to write a concise, evidence-based \
explanation that justifies this classification to a non-legal user.

Guidelines:
- Reference specific language from the clause that supports the label.
- Reference similar clauses (provided below) to show precedent.
- Mention the classifier's confidence level naturally (e.g., "high confidence", \
"moderate confidence", "borderline").
- If confidence is low or split between labels, acknowledge the ambiguity.
- Keep the explanation to 2-4 sentences.
- Do NOT re-evaluate or second-guess the classifier — explain its reasoning.

IMPORTANT: An openly declared, transparent policy is fair even if unfavorable. \
Unfairness means vagueness, unreviewable discretion, or egregious one-sidedness \
that a reasonable user would not expect."""


def _format_confidence(confidence: dict[str, float]) -> str:
    """Format per-class confidence scores as a readable string."""
    lines = []
    for label in config.LABELS:
        pct = confidence.get(label, 0) * 100
        lines.append(f"  - {label}: {pct:.1f}%")
    return "\n".join(lines)


def build_explanation_messages(
    clause: str,
    predicted_label: str,
    confidence: dict[str, float],
    examples: list,
) -> list[dict]:
    """Build messages for the SML to explain a BERT classification.

    Args:
        clause: The TOS clause text.
        predicted_label: The label assigned by BERT.
        confidence: Per-class softmax probabilities from BERT.
        examples: List of ``RetrievedExample`` objects from the retriever.
    """
    # Format retrieved examples
    example_lines = []
    for ex in examples:
        example_lines.append(
            f'Clause: "{_truncate(ex.text, max_chars=200)}"\n'
            f"Label: {ex.label}"
        )
    examples_block = "\n\n".join(example_lines) if example_lines else "(no similar clauses found)"

    confidence_block = _format_confidence(confidence)

    user_content = (
        f'A BERT classifier analyzed this TOS clause:\n\n'
        f'"{clause}"\n\n'
        f"Classification: **{predicted_label}**\n\n"
        f"Confidence scores:\n{confidence_block}\n\n"
        f"Similar clauses from precedent (most relevant first):\n\n"
        f"{examples_block}\n\n"
        f"Explain why this clause was classified as **{predicted_label}**. "
        f"Reference specific language from the clause and the similar clauses "
        f"above. Respond with ONLY the explanation text, no JSON, no other formatting."
    )

    return [
        {"role": "system", "content": _EXPLANATION_SYSTEM},
        {"role": "user", "content": user_content},
    ]
