"""
Minimal unit tests for the chunking logic — the part of the pipeline most
worth testing in isolation, since a chunking bug silently degrades every
downstream retrieval without throwing an error.
"""

from src.ingest import Chunk, chunk_text


def test_short_text_becomes_single_chunk():
    text = "This is a short paragraph.\n\nIt has two parts, but both are tiny."
    chunks = chunk_text(text, source="test.txt", max_words=180)
    assert len(chunks) == 1
    assert chunks[0].source == "test.txt"
    assert chunks[0].chunk_index == 0


def test_long_paragraph_is_hard_split():
    long_paragraph = " ".join(f"word{i}" for i in range(500))
    chunks = chunk_text(long_paragraph, source="long.txt", max_words=180, overlap_words=20)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.text.split()) <= 180


def test_overlap_carries_context_between_chunks():
    # Two paragraphs that individually fit, but together exceed max_words,
    # should produce two chunks where the second starts with the tail of
    # the first (the overlap window).
    para_a = " ".join(f"alpha{i}" for i in range(100))
    para_b = " ".join(f"beta{i}" for i in range(100))
    text = f"{para_a}\n\n{para_b}"

    chunks = chunk_text(text, source="test.txt", max_words=120, overlap_words=15)
    assert len(chunks) == 2
    overlap_words = chunks[0].text.split()[-15:]
    assert all(w in chunks[1].text for w in overlap_words)


def test_doc_id_is_deterministic():
    c1 = Chunk(text="hello", source="a.txt", chunk_index=2)
    c2 = Chunk(text="different text", source="a.txt", chunk_index=2)
    assert c1.doc_id == c2.doc_id == "a.txt::2"
