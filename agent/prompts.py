"""Prompt templates for zero-shot and few-shot TOS clause classification.

Both modes share one system message describing the task and the three
labels. Qwen3 is a hybrid-reasoning model that emits a <think>...</think>
block by default; we append `/no_think` to suppress it, since a 1.7B model's
context budget is better spent on few-shot examples than on chain-of-thought,
and the classifier's parser strips any stray <think> block defensively
regardless.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config  # noqa: E402

SYSTEM_PROMPT = """You are a legal analyst classifying clauses from Terms of \
Service (ToS) documents by how fair they are to the end user (the consumer \
agreeing to the terms, not the company).

Classify each clause into exactly one of these three labels:

- clearly_fair: The clause is balanced, transparent, and does not \
disadvantage the user in any notable way.
- potentially_unfair: The clause could disadvantage the user depending on \
interpretation or context (e.g. broad discretion for the company, vague \
notice requirements, one-sided but not egregious terms).
- clearly_unfair: The clause is one-sided against the user in a clear, \
significant way (e.g. waiving legal rights, unilateral liability disclaimers, \
mandatory arbitration with class-action waiver, unreasonable termination \
rights without recourse).

Respond with ONLY a single JSON object, no other text, in exactly this form:
{"label": "<one of clearly_fair, potentially_unfair, clearly_unfair>", "reason": "<one sentence explaining why>"}

/no_think"""


def _format_clause_block(clause: str) -> str:
    return f'Clause: "{clause}"\n\nRespond with the JSON object now.'


def build_zero_shot_messages(clause: str) -> list[dict]:
    """System + user message pair for zero-shot classification."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _format_clause_block(clause)},
    ]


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
        example_lines.append(f'Clause: "{ex.text}"\nLabel: {ex.label}')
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
