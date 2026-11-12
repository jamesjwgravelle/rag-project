"""
Stage 3-4: Embedding & Vector Store.

Embeds chunks with a small local sentence-transformers model (no API cost,
runs on CPU fine for a dataset this size) and stores them in a persistent
Chroma collection on disk.

Swapping the embedding model later (e.g. to Voyage AI or OpenAI) only
means changing EMBEDDING_MODEL_NAME and the embed_texts() function -
everything downstream (storage, retrieval) is agnostic to where the
vectors came from.
"""

from __future__ import annotations

from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from src.ingest import Chunk, ingest

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "policy_docs"
PERSIST_DIR = Path(__file__).resolve().parent.parent / "chroma_db"

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = get_model()
    # normalize_embeddings=True makes cosine similarity equivalent to a dot
    # product, which is what Chroma's default "l2"/"cosine" space expects.
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return vectors.tolist()


def get_collection():
    client = chromadb.PersistentClient(path=str(PERSIST_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def build_index(raw_dir: Path, reset: bool = True) -> int:
    """Chunk every document in raw_dir, embed each chunk, and store it."""
    client = chromadb.PersistentClient(path=str(PERSIST_DIR))

    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    chunks: list[Chunk] = ingest(raw_dir)
    if not chunks:
        print(f"No .txt files found in {raw_dir}")
        return 0

    texts = [c.text for c in chunks]
    embeddings = embed_texts(texts)

    collection.add(
        ids=[c.doc_id for c in chunks],
        embeddings=embeddings,
        documents=texts,
        metadatas=[{"source": c.source, "chunk_index": c.chunk_index} for c in chunks],
    )
    return len(chunks)


if __name__ == "__main__":
    raw_dir = Path(__file__).resolve().parent.parent / "data" / "raw"
    n = build_index(raw_dir)
    print(f"Indexed {n} chunks into Chroma collection '{COLLECTION_NAME}' at {PERSIST_DIR}")
