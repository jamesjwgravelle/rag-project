"""
CLI entry point tying the whole pipeline together.

Usage:
    python -m src.pipeline ingest
    python -m src.pipeline ask "How long do we retain financial records?"
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.embed_store import build_index
from src.generate import generate_answer
from src.retrieve import retrieve

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def cmd_ingest(args: argparse.Namespace) -> None:
    n = build_index(RAW_DIR, reset=not args.append)
    print(f"Indexed {n} chunks from {RAW_DIR}")


def cmd_ask(args: argparse.Namespace) -> None:
    query = args.question
    chunks = retrieve(query, top_k=args.top_k)

    print(f"\n=== Retrieved {len(chunks)} chunks ===")
    for c in chunks:
        print(f"  [{c.score:.3f}] {c.source} (chunk {c.chunk_index})")

    print("\n=== Answer ===")
    print(generate_answer(query, chunks))


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal RAG pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Chunk, embed, and index documents")
    ingest_parser.add_argument(
        "--append", action="store_true", help="Add to existing index instead of rebuilding"
    )
    ingest_parser.set_defaults(func=cmd_ingest)

    ask_parser = subparsers.add_parser("ask", help="Ask a question against the index")
    ask_parser.add_argument("question", type=str)
    ask_parser.add_argument("--top-k", type=int, default=4)
    ask_parser.set_defaults(func=cmd_ask)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
