"""
FastAPI service exposing the RAG pipeline as a small web app.

Run with:
    uvicorn src.api:app --reload

This is intentionally thin: it does no new logic, it just calls the same
retrieve.py / generate.py functions the CLI uses, and wraps them in two
HTTP endpoints plus a static frontend.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.generate import generate_answer
from src.retrieve import retrieve

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(title="Privacy Findings RAG")


class AskRequest(BaseModel):
    question: str
    top_k: int = 4


class RetrievedChunkOut(BaseModel):
    text: str
    source: str
    chunk_index: int
    score: float


class AskResponse(BaseModel):
    answer: str
    chunks: list[RetrievedChunkOut]


@app.post("/api/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        chunks = retrieve(question, top_k=req.top_k)
    except Exception as e:
        # Most common cause: the index hasn't been built yet (no chroma_db/).
        raise HTTPException(
            status_code=503,
            detail=f"Retrieval failed - has the index been built? ({e})",
        ) from e

    answer = generate_answer(question, chunks)

    return AskResponse(
        answer=answer,
        chunks=[
            RetrievedChunkOut(
                text=c.text, source=c.source, chunk_index=c.chunk_index, score=c.score
            )
            for c in chunks
        ],
    )


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


# Serve the frontend last, so /api/* routes above take precedence.
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
