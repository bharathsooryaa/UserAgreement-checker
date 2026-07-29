"""Similarity-search retriever over the ChromaDB few-shot pool.

Loads the persisted collection once and exposes ``retrieve(clause, k)`` for
use by the classifier's few-shot prompt builder. Also runnable standalone as
a sanity check on retrieval quality:

    python -m rag.retriever --query "You agree to binding arbitration..."
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config  # noqa: E402


@dataclass
class RetrievedExample:
    text: str
    label: str
    score: float  # lower = more similar (Chroma's default is L2 distance)


class Retriever:
    """Thin wrapper around a persisted Chroma collection.

    Instantiate once and reuse; loading the embedding model per-query would
    be needlessly slow.
    """

    def __init__(self):
        from langchain_chroma import Chroma
        from langchain_huggingface import HuggingFaceEmbeddings

        if not Path(config.CHROMA_PATH).exists():
            raise FileNotFoundError(
                f"No vector store found at {config.CHROMA_PATH}. "
                "Run `python -m rag.store` first."
            )

        self._embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
        )
        self._store = Chroma(
            collection_name=config.COLLECTION_NAME,
            embedding_function=self._embeddings,
            persist_directory=config.CHROMA_PATH,
        )

    def retrieve(self, clause: str, k: int = config.DEFAULT_K) -> list[RetrievedExample]:
        """Return the k most similar labeled clauses, most-similar last.

        Ordered least-similar-first so that when formatted into a few-shot
        prompt, the closest match sits nearest the query clause.
        """
        results = self._store.similarity_search_with_score(clause, k=k)
        examples = [
            RetrievedExample(text=doc.page_content, label=doc.metadata["label"], score=score)
            for doc, score in results
        ]
        examples.reverse()
        return examples

    def retrieve_stratified(
        self, clause: str, k: int = config.DEFAULT_K
    ) -> list[RetrievedExample]:
        """Return k examples with at least one from each label, most-similar last.

        Fetches the top matches per label via metadata-filtered queries, then
        assembles a k-sized set guaranteed to include all three labels.  Extra
        slots are filled from the unfiltered top results.
        """
        labels = config.LABELS
        per_label = {}
        for label in labels:
            results = self._store.similarity_search_with_score(
                clause, k=k, filter={"label": label}
            )
            per_label[label] = [
                RetrievedExample(
                    text=doc.page_content, label=doc.metadata["label"], score=score
                )
                for doc, score in results
            ]

        # Also get unfiltered top-k for filling remaining slots
        unfiltered = self._store.similarity_search_with_score(clause, k=k * 3)
        unfiltered_examples = [
            RetrievedExample(text=doc.page_content, label=doc.metadata["label"], score=score)
            for doc, score in unfiltered
        ]

        selected: list[RetrievedExample] = []
        seen_texts: set[str] = set()

        # Take the best (lowest-score) example from each label
        for label in labels:
            for ex in per_label[label]:
                if ex.text not in seen_texts:
                    selected.append(ex)
                    seen_texts.add(ex.text)
                    break

        # Fill remaining slots from unfiltered results, skipping duplicates
        for ex in unfiltered_examples:
            if len(selected) >= k:
                break
            if ex.text not in seen_texts:
                selected.append(ex)
                seen_texts.add(ex.text)

        # Sort least-similar-first so nearest is last (closest to query)
        selected.sort(key=lambda e: e.score, reverse=True)
        return selected[:k]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", required=True, help="Clause text to search for.")
    parser.add_argument("--k", type=int, default=config.DEFAULT_K)
    args = parser.parse_args()

    retriever = Retriever()
    examples = retriever.retrieve(args.query, k=args.k)

    print(f"Query: {args.query}\n")
    print(f"Top {len(examples)} neighbours (nearest last):")
    for i, ex in enumerate(examples, 1):
        print(f"\n[{i}] label={ex.label} distance={ex.score:.4f}")
        print(f"    {ex.text}")


if __name__ == "__main__":
    main()
