# Minimal RAG Pipeline

A small, from-scratch Retrieval-Augmented Generation (RAG) pipeline built to
understand — and demonstrate — every stage of the process end to end, rather
than relying on a framework that hides the mechanics.

Currently indexed over a placeholder dataset of four fictional corporate
policy documents (`data/raw/`). The structure (numbered sections, defined
terms, cross-references) is intentionally similar to real regulatory and
legal text, so the pipeline can be repointed at a real legal/regulatory
corpus (e.g. Ontario Energy Board decisions) with no changes to the code —
just different `.txt` files in `data/raw/`.

## Architecture

```
data/raw/*.txt
      │
      ▼
 ingest.py        – structure-aware chunking (paragraph-packed, with overlap)
      │
      ▼
 embed_store.py   – embeds chunks (BAAI/bge-small-en-v1.5) → Chroma vector store
      │
      ▼
 retrieve.py      – dense (cosine similarity) retrieval, top-k chunks
      │
      ▼
 generate.py      – builds a grounded prompt, calls a local Ollama model
      │
      ▼
 pipeline.py      – CLI entry point tying it all together
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

Generation uses [Ollama](https://ollama.com) running locally. Pull a model
once Ollama is installed:

```bash
ollama pull llama3.1:8b
```

(Retrieval works independently of this — if Ollama isn't running, the
pipeline prints the prompt it would have sent instead of failing.)

## Usage

Build the index (chunk → embed → store):

```bash
python -m src.pipeline ingest
```

Ask a question:

```bash
python -m src.pipeline ask "How long do we have to retain financial records?"
```

This prints the retrieved chunks (with similarity scores and source
filenames) followed by the generated, cited answer.

## Tests

```bash
pytest tests/ -v
```

## Design notes / what's intentionally simple right now

This is stage one of a build — dense retrieval only, no reranking, no
hybrid (keyword + vector) search, no eval harness yet. Planned next:

- [ ] Hybrid search (BM25 + dense, reciprocal rank fusion)
- [ ] Cross-encoder reranking on the top-k candidates
- [ ] Small hand-labeled eval set + retrieval recall@k metric
- [ ] Swap placeholder dataset for a real legal/regulatory corpus
