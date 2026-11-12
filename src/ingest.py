"""
Stage 1-2: Ingestion & Chunking.

Loads raw text documents and splits them into overlapping chunks along
paragraph boundaries where possible (structure-aware), falling back to a
hard token/word-count split for any paragraph that's too long on its own.

Each chunk carries metadata (source file, chunk index) so we can cite it
later and so a human can always trace an answer back to its source.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Chunk:
    text: str
    source: str
    chunk_index: int
    doc_id: str = field(default="")

    def __post_init__(self) -> None:
        if not self.doc_id:
            self.doc_id = f"{self.source}::{self.chunk_index}"


def load_documents(raw_dir: Path) -> list[tuple[str, str]]:
    """Return a list of (filename, full_text) for every .txt file in raw_dir."""
    docs = []
    for path in sorted(raw_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        docs.append((path.name, text))
    return docs


def _split_into_paragraphs(text: str) -> list[str]:
    # Blank-line-separated paragraphs; this keeps numbered sections and
    # definitions intact rather than slicing mid-sentence.
    raw_paragraphs = re.split(r"\n\s*\n", text.strip())
    return [p.strip() for p in raw_paragraphs if p.strip()]


def _word_count(text: str) -> int:
    return len(text.split())


def chunk_text(
    text: str,
    source: str,
    max_words: int = 180,
    overlap_words: int = 30,
) -> list[Chunk]:
    """
    Structure-aware chunking: pack whole paragraphs together up to
    max_words, with overlap_words of trailing context carried into the
    next chunk so a concept split across a chunk boundary isn't lost.
    """
    paragraphs = _split_into_paragraphs(text)
    chunks: list[Chunk] = []
    current_words: list[str] = []

    def flush():
        if current_words:
            chunk_text_value = " ".join(current_words)
            chunks.append(Chunk(text=chunk_text_value, source=source, chunk_index=len(chunks)))

    for para in paragraphs:
        para_words = para.split()

        # A single paragraph longer than max_words gets hard-split on its own.
        if _word_count(para) > max_words:
            flush()
            current_words = []
            for i in range(0, len(para_words), max_words - overlap_words):
                piece = para_words[i : i + max_words]
                chunks.append(
                    Chunk(text=" ".join(piece), source=source, chunk_index=len(chunks))
                )
            continue

        # Would adding this paragraph overflow the current chunk?
        if _word_count(" ".join(current_words)) + len(para_words) > max_words:
            flush()
            # carry overlap forward from the end of the chunk we just flushed
            overlap = current_words[-overlap_words:] if current_words else []
            current_words = overlap + para_words
        else:
            current_words.extend(para_words)

    flush()
    return chunks


def ingest(raw_dir: Path) -> list[Chunk]:
    all_chunks: list[Chunk] = []
    for filename, text in load_documents(raw_dir):
        all_chunks.extend(chunk_text(text, source=filename))
    return all_chunks


if __name__ == "__main__":
    raw_dir = Path(__file__).resolve().parent.parent / "data" / "raw"
    chunks = ingest(raw_dir)
    print(f"Loaded {len(chunks)} chunks from {raw_dir}")
    for c in chunks[:3]:
        print(f"\n--- {c.doc_id} ({_word_count(c.text)} words) ---")
        print(c.text[:200], "...")
