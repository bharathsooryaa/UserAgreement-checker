"""Build the ChromaDB vector store used as the few-shot retrieval pool.

Embeds every clause in ``data/rag_pool.jsonl`` (the dataset's ``train``
split) with a local sentence-transformers model and persists it to disk.
Idempotent by default: if a collection already exists with the expected
row count, ingestion is skipped unless ``--rebuild`` is passed.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config  # noqa: E402


def load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )


def build_store(rebuild: bool = False, batch_size: int = 256):
    from langchain_chroma import Chroma
    from tqdm import tqdm

    if not config.RAG_POOL_PATH.exists():
        raise FileNotFoundError(
            f"{config.RAG_POOL_PATH} not found. Run data/download.py first."
        )

    rows = load_rows(config.RAG_POOL_PATH)
    print(f"Loaded {len(rows)} clauses from {config.RAG_POOL_PATH}")

    chroma_path = Path(config.CHROMA_PATH)
    if rebuild and chroma_path.exists():
        print(f"--rebuild passed: removing existing store at {chroma_path}")
        shutil.rmtree(chroma_path)

    embeddings = get_embeddings()

    if chroma_path.exists() and not rebuild:
        store = Chroma(
            collection_name=config.COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=config.CHROMA_PATH,
        )
        existing = store._collection.count()
        if existing == len(rows):
            print(
                f"Store already has {existing} rows (matches source). "
                "Skipping ingest. Pass --rebuild to force."
            )
            return store
        print(
            f"Store has {existing} rows but source has {len(rows)}. "
            "Rebuilding."
        )
        shutil.rmtree(chroma_path)

    store = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=config.CHROMA_PATH,
    )

    texts = [r["text"] for r in rows]
    metadatas = [{"label": r["label"]} for r in rows]

    for i in tqdm(range(0, len(texts), batch_size), desc="Ingesting"):
        store.add_texts(
            texts=texts[i : i + batch_size],
            metadatas=metadatas[i : i + batch_size],
        )

    count = store._collection.count()
    print(f"Ingested. Collection count = {count}")
    if count != len(rows):
        print(
            f"WARNING: expected {len(rows)} rows in the store but found {count}."
        )
    return store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete and rebuild the vector store from scratch.",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    build_store(rebuild=args.rebuild, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
