"""
Stage 5: Retrieval.

Pure dense (vector similarity) retrieval for now - this is the baseline
everyone beats with hybrid search + reranking later. Kept in its own
module so we can swap/extend the retrieval strategy without touching
embedding or generation code.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.embed_store import embed_texts, get_collection


@dataclass
class RetrievedChunk:
    text: str
    source: str
    chunk_index: int
    score: float  # cosine similarity, higher = more relevant


def retrieve(query: str, top_k: int = 4) -> list[RetrievedChunk]:
    collection = get_collection()
    query_embedding = embed_texts([query])[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )

    retrieved = []
    for text, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        # Chroma returns cosine *distance* (0 = identical); convert to a
        # similarity score (1 = identical) which is more intuitive to read.
        similarity = 1 - distance
        retrieved.append(
            RetrievedChunk(
                text=text,
                source=metadata["source"],
                chunk_index=metadata["chunk_index"],
                score=similarity,
            )
        )
    return retrieved


if __name__ == "__main__":
    import sys

    query = " ".join(sys.argv[1:]) or "How long do we keep financial records?"
    print(f"Query: {query}\n")
    for r in retrieve(query):
        print(f"[{r.score:.3f}] {r.source} (chunk {r.chunk_index})")
        print(f"  {r.text[:180]}...\n")
