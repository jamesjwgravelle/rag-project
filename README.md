# Privacy-Findings RAG Pipeline

A small, from-scratch Retrieval-Augmented Generation (RAG) pipeline built to
understand — and demonstrate — every stage of the process end to end, rather
than relying on a framework that hides the mechanics.

Indexed over four real Canadian privacy-regulator findings (`data/raw/`),
each summarized from the public decision with its citation preserved:

- **Clearview AI** (PIPEDA Findings #2021-001) — biometric data, facial
  recognition, consent, appropriate purpose
- **Tim Hortons app** (PIPEDA Findings #2022-001) — location tracking,
  consent, data minimization, accountability/PIA
- **LifeLabs breach** (Ontario IPC PHIPA Decision 122 / BC OIPC IR 20-02) —
  security safeguards, breach notification, PHIPA
- **Home Depot / Meta** (PIPEDA Findings #2023-001) — ad-tech data sharing,
  meaningful consent, third-party processor terms

Chosen for variety (consent, biometrics/AI, breach response, ad-tech data
sharing) so retrieval has to do real work distinguishing between them, and
for direct relevance to AI-governance/privacy-compliance roles. The pipeline
is agnostic to the dataset — swapping in a different corpus (e.g. a different
jurisdiction's decisions) is just different `.txt` files in `data/raw/`.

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
python -m src.pipeline ask "Why wasn't implied consent enough in the Home Depot case?"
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
