"""
Integrity checks for the eval sets themselves.

An eval set with a typo in a filename or a phrase that doesn't actually
appear in the document will silently report failures that aren't
retrieval's fault. These tests catch that, without needing the embedding
model or a built index.
"""

import json
from pathlib import Path

import pytest

from src.eval import BASIC_EVAL_FILE, HARD_EVAL_FILE, load_eval_set, normalize
from src.ingest import ingest

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
VALID_CATEGORIES = {"basic", "paraphrase", "multi_doc", "chunk_level", "unanswerable"}


@pytest.fixture(scope="module")
def chunks_by_source():
    by_source: dict[str, list[str]] = {}
    for chunk in ingest(RAW_DIR):
        by_source.setdefault(chunk.source, []).append(normalize(chunk.text))
    return by_source


@pytest.mark.parametrize("path", [BASIC_EVAL_FILE, HARD_EVAL_FILE])
def test_eval_file_is_valid_json(path):
    with open(path, encoding="utf-8") as f:
        assert isinstance(json.load(f), list)


@pytest.mark.parametrize("path", [BASIC_EVAL_FILE, HARD_EVAL_FILE])
def test_expected_sources_exist(path, chunks_by_source):
    for case in load_eval_set(path):
        for source in case["expected_sources"]:
            assert source in chunks_by_source, f"{source!r} not in data/raw ({case['question']})"


@pytest.mark.parametrize("path", [BASIC_EVAL_FILE, HARD_EVAL_FILE])
def test_categories_are_known(path):
    for case in load_eval_set(path):
        assert case["category"] in VALID_CATEGORIES, case


def test_unanswerable_cases_have_no_expected_sources():
    for case in load_eval_set(HARD_EVAL_FILE):
        if case["category"] == "unanswerable":
            assert case["expected_sources"] == [], case["question"]
        else:
            assert case["expected_sources"], case["question"]


def test_expected_phrases_fit_inside_a_single_chunk(chunks_by_source):
    # If a phrase is split across a chunk boundary, no single retrieved
    # chunk could ever contain it, and the phrase check would always fail.
    for case in load_eval_set(HARD_EVAL_FILE):
        phrase = case.get("expected_phrase")
        if not phrase:
            continue
        needle = normalize(phrase)
        found = any(
            needle in chunk
            for source in case["expected_sources"]
            for chunk in chunks_by_source[source]
        )
        assert found, f'phrase "{phrase}" not found in any chunk of {case["expected_sources"]}'
