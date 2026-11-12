"""
Stage 6: Generation.

Takes retrieved chunks + the user's question, builds a grounded prompt,
and calls a local Ollama model. If Ollama isn't running/reachable, we
degrade gracefully and just show what would have been sent to the model -
useful for demoing the retrieval half of the pipeline on a machine
without Ollama installed.
"""

from __future__ import annotations

from src.retrieve import RetrievedChunk

OLLAMA_MODEL = "llama3.1:8b"  # swap for whatever you have pulled locally

SYSTEM_PROMPT = (
    "You are a privacy-law research assistant answering questions using ONLY the "
    "provided excerpts from real Canadian privacy regulator findings (OPC, IPC, "
    "OIPC). Cite the source filename for every claim you make, like "
    "(source: clearview_ai_finding.txt). If the excerpts don't contain the "
    "answer, say so explicitly instead of guessing."
)


def build_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    context_blocks = []
    for c in chunks:
        context_blocks.append(f"[Source: {c.source}]\n{c.text}")
    context = "\n\n---\n\n".join(context_blocks)

    return (
        f"Context excerpts:\n\n{context}\n\n"
        f"---\n\nQuestion: {query}\n\n"
        f"Answer using only the context above, with inline source citations."
    )


def generate_answer(query: str, chunks: list[RetrievedChunk]) -> str:
    prompt = build_prompt(query, chunks)

    try:
        import ollama

        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        return response["message"]["content"]
    except Exception as e:
        return (
            f"[Could not reach Ollama model '{OLLAMA_MODEL}' ({e}).\n"
            f"Here is the prompt that would have been sent — pull a model with "
            f"`ollama pull {OLLAMA_MODEL}` and make sure the Ollama server is "
            f"running, then re-run this.]\n\n{prompt}"
        )


if __name__ == "__main__":
    import sys

    from src.retrieve import retrieve

    query = " ".join(sys.argv[1:]) or "How long do we keep financial records?"
    chunks = retrieve(query)
    print(generate_answer(query, chunks))
