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
      │
      ▼
 api.py           – FastAPI service exposing the pipeline over HTTP
      │
      ▼
 static/          – vanilla HTML/CSS/JS frontend (served by api.py)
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

## Web UI

Once the index is built (`python -m src.pipeline ingest`), run the API
server:

```bash
uvicorn src.api:app --reload
```

Then open `http://localhost:8000` in a browser. The frontend is a single
static page (`static/index.html` + `style.css` + `app.js`, no build step,
no framework) that calls one endpoint:

- `POST /api/ask` — body `{"question": "...", "top_k": 4}`, returns the
  generated answer plus the retrieved chunks (source, chunk index,
  similarity score).

This is a thin layer: `src/api.py` calls the exact same `retrieve()` and
`generate_answer()` functions the CLI uses — no logic is duplicated between
the two interfaces.

## Tests

```bash
pytest tests/ -v
```

## Retrieval evaluation

Hand-labeled eval sets are run against the live retrieval pipeline to
measure retrieval quality instead of eyeballing a few demo queries.

```bash
python -m src.eval                          # basic set
python -m src.eval --hard                   # hard set
python -m src.eval --hard --with-generation # also test unanswerable questions end to end
```

**Metrics**

- **Recall@k**: fraction of questions where *all* expected source documents
  appear in the top-k retrieved chunks.
- **Hit@1**: fraction where the top-ranked chunk comes from an expected
  source.
- **Phrase hit**: fraction where at least one retrieved chunk contains the
  specific passage holding the answer. Retrieving the right *document* isn't
  enough if the right *section* didn't come back.
- **Declined**: for questions the corpus can't answer, fraction where the
  model said so instead of answering anyway.

**Why there are two eval sets**

The basic set (`tests/eval_questions.json`) scored 100% recall@4 and 100%
hit@1 on the first run. That was a warning sign, not a result: every
question names the company involved, and each company appears in only one
document, so retrieval can succeed by matching the name alone.

The hard set (`tests/eval_questions_hard.json`) removes that shortcut and
tests four things the basic set can't:

| Category | What it tests |
|---|---|
| `paraphrase` | No company names; the question's wording differs from the document's legal terms |
| `multi_doc` | The answer spans two or three documents, and all of them must be retrieved |
| `chunk_level` | The specific section holding the answer must be retrieved, not just the right file |
| `unanswerable` | The corpus doesn't contain the answer. Retrieval always returns *something*, so only the generation step can get these right, by declining instead of answering from training memory |

The `unanswerable` category is the grounding test. One question asks which
security firm detected the LifeLabs breach. The real-world answer is public,
but this corpus never names the firm, so a model that names one is answering
from memory rather than from the documents. That's a grounding failure even
when the answer happens to be correct.

`tests/test_eval_set.py` checks the eval sets themselves: that every
expected source exists and every expected phrase sits inside a single chunk.
A typo in an eval file would otherwise show up as a retrieval failure.

## Design notes / what's intentionally simple right now

This is stage one of a build — dense retrieval only, no reranking, no
hybrid (keyword + vector) search. Planned next:

- [ ] Hybrid search (BM25 + dense, reciprocal rank fusion)
- [ ] Cross-encoder reranking on the top-k candidates
