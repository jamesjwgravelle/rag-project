"""
Stage 7: Retrieval evaluation.

Runs a hand-labeled set of eval questions through the retrieval pipeline
and reports standard retrieval metrics, broken down by question category.

Two eval sets ship with the repo:

- tests/eval_questions.json (basic): every question names the company,
  so retrieval can succeed just by matching the name. Useful as a smoke
  test, but too easy to say much about retrieval quality.
- tests/eval_questions_hard.json (hard): questions without company names
  (paraphrase), questions whose answer spans several documents
  (multi_doc), questions where the specific section matters (chunk_level),
  and questions the corpus cannot answer (unanswerable).

Metrics, for answerable questions:
- Recall@k: fraction of questions where ALL expected source documents
  appear in the top-k retrieved chunks.
- Hit@1: fraction where the top-ranked chunk comes from an expected source.
- Phrase hit: for questions with an expected_phrase, fraction where at
  least one retrieved chunk actually contains that phrase. This is a
  chunk-level check: the right document isn't enough if the chunk
  holding the answer wasn't retrieved.

Unanswerable questions can't be scored at the retrieval level, since
retrieval always returns *something*. Their top similarity score is
reported for inspection, and with --with-generation the answer from the
LLM is checked for an explicit "not in the documents" response. That
check is a simple keyword heuristic, so the answers are printed for
manual review as well.

Usage:
    python -m src.eval                      # basic set
    python -m src.eval --hard               # hard set
    python -m src.eval --hard --with-generation
    python -m src.eval --file path/to/set.json --top-k 6
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.retrieve import retrieve

TESTS_DIR = Path(__file__).resolve().parent.parent / "tests"
BASIC_EVAL_FILE = TESTS_DIR / "eval_questions.json"
HARD_EVAL_FILE = TESTS_DIR / "eval_questions_hard.json"

# Phrases that indicate the model declined to answer from the excerpts.
# A heuristic, not a guarantee, which is why answers are also printed.
REFUSAL_MARKERS = [
    "not found",
    "not contain",
    "don't contain",
    "doesn't contain",
    "do not contain",
    "does not contain",
    "not mentioned",
    "isn't mentioned",
    "is not mentioned",
    "not mention",
    "no information",
    "not specified",
    "not specify",
    "not provided",
    "not state",
    "not say",
    "cannot be determined",
    "can't be determined",
    "unable to find",
    "no mention",
]


def normalize(text: str) -> str:
    """Lowercase and collapse whitespace, so phrase checks survive chunking."""
    return " ".join(text.lower().split())


def load_eval_set(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        cases = json.load(f)

    # Accept the older single-source format ("expected_source") as well.
    for case in cases:
        if "expected_sources" not in case:
            single = case.get("expected_source")
            case["expected_sources"] = [single] if single else []
        case.setdefault("category", "basic")
    return cases


def _is_refusal(answer: str) -> bool:
    text = normalize(answer)
    return any(marker in text for marker in REFUSAL_MARKERS)


def run_eval(
    path: Path = BASIC_EVAL_FILE,
    top_k: int = 4,
    with_generation: bool = False,
    verbose: bool = True,
) -> dict:
    cases = load_eval_set(path)
    results = []

    if verbose:
        print(f"Eval set: {path.name}  |  top_k={top_k}\n")

    for case in cases:
        question = case["question"]
        category = case["category"]
        expected = case["expected_sources"]
        phrase = case.get("expected_phrase")

        retrieved = retrieve(question, top_k=top_k)
        sources = [r.source for r in retrieved]
        top_score = retrieved[0].score if retrieved else 0.0

        result = {
            "question": question,
            "category": category,
            "expected": expected,
            "retrieved": sources,
            "top_score": top_score,
        }

        if expected:
            result["recall_hit"] = set(expected).issubset(sources)
            result["hit_at_1"] = bool(sources) and sources[0] in expected
            if phrase:
                needle = normalize(phrase)
                result["phrase_hit"] = any(needle in normalize(r.text) for r in retrieved)

            if verbose:
                marks = [
                    f"{'✓' if result['recall_hit'] else '✗'} recall",
                    f"{'✓' if result['hit_at_1'] else '✗'} top-1",
                ]
                if phrase:
                    marks.append(f"{'✓' if result['phrase_hit'] else '✗'} phrase")
                print(f"[{category}] {'  '.join(marks)}  {question}")
                if not result["recall_hit"] or (phrase and not result["phrase_hit"]):
                    print(f"    expected: {expected}" + (f'  phrase: "{phrase}"' if phrase else ""))
                    print(f"    got:      {sources}")
        else:
            # Unanswerable: retrieval can't be "right", only generation can.
            if verbose:
                print(f"[{category}] top score {top_score:.3f}  {question}")
                print(f"    retrieved: {sources}")

            if with_generation:
                from src.generate import generate_answer

                answer = generate_answer(question, retrieved)
                if answer.startswith("[Could not reach Ollama"):
                    result["refused"] = None
                    if verbose:
                        print("    generation: skipped (Ollama not reachable)")
                else:
                    result["refused"] = _is_refusal(answer)
                    result["answer"] = answer
                    if verbose:
                        verdict = "✓ declined" if result["refused"] else "✗ answered anyway (check for hallucination)"
                        print(f"    generation: {verdict}")
                        snippet = " ".join(answer.split())[:300]
                        print(f"    answer: {snippet}{'...' if len(answer) > 300 else ''}")

        results.append(result)

    summary = _summarize(results)
    if verbose:
        _print_summary(summary, top_k)

    return {"top_k": top_k, "eval_file": path.name, "summary": summary, "results": results}


def _summarize(results: list[dict]) -> dict:
    by_category: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_category[r["category"]].append(r)

    def rate(items: list[dict], key: str) -> tuple[int, int]:
        scored = [r for r in items if r.get(key) is not None and key in r]
        return sum(bool(r[key]) for r in scored), len(scored)

    summary = {}
    for category, items in by_category.items():
        summary[category] = {
            "n": len(items),
            "recall": rate(items, "recall_hit"),
            "hit_at_1": rate(items, "hit_at_1"),
            "phrase": rate(items, "phrase_hit"),
            "refused": rate(items, "refused"),
        }

    answerable = [r for r in results if r["expected"]]
    summary["_overall"] = {
        "n": len(answerable),
        "recall": rate(answerable, "recall_hit"),
        "hit_at_1": rate(answerable, "hit_at_1"),
        "phrase": rate(answerable, "phrase_hit"),
        "refused": rate([r for r in results if not r["expected"]], "refused"),
    }
    return summary


def _fmt(pair: tuple[int, int]) -> str:
    hits, total = pair
    if total == 0:
        return "   -"
    return f"{hits / total:4.0%} ({hits}/{total})"


def _print_summary(summary: dict, top_k: int) -> None:
    print(f"\n{'=' * 72}")
    header = f"{'category':<14}{'n':>3}   {'recall@' + str(top_k):<14}{'hit@1':<14}{'phrase':<14}{'declined':<12}"
    print(header)
    print("-" * 72)
    for category, s in summary.items():
        if category == "_overall":
            continue
        print(
            f"{category:<14}{s['n']:>3}   {_fmt(s['recall']):<14}{_fmt(s['hit_at_1']):<14}"
            f"{_fmt(s['phrase']):<14}{_fmt(s['refused']):<12}"
        )
    o = summary["_overall"]
    print("-" * 72)
    print(
        f"{'answerable':<14}{o['n']:>3}   {_fmt(o['recall']):<14}{_fmt(o['hit_at_1']):<14}"
        f"{_fmt(o['phrase']):<14}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--hard", action="store_true", help="Use the hard eval set")
    parser.add_argument("--file", type=Path, help="Path to a custom eval set JSON file")
    parser.add_argument(
        "--with-generation",
        action="store_true",
        help="For unanswerable questions, run the LLM and check it declines (needs Ollama)",
    )
    args = parser.parse_args()

    eval_path = args.file or (HARD_EVAL_FILE if args.hard else BASIC_EVAL_FILE)
    run_eval(path=eval_path, top_k=args.top_k, with_generation=args.with_generation)
