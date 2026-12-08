"""Tests for evaluation test cases (no Groq or database calls)."""

import json

import pytest

from app.evaluation import load_test_cases
from app.ingestion import DOCUMENT_TYPES

KNOWN_DOCUMENTS = {f"{name}.pdf" for name in DOCUMENT_TYPES}


def test_load_test_cases_reads_valid_file(tmp_path) -> None:
    file = tmp_path / "cases.jsonl"
    record = {"question": "Q?", "ground_truth": "A.", "expected_source": "a.pdf"}
    file.write_text(json.dumps(record) + "\n\n", encoding="utf-8")
    cases = load_test_cases(file)
    assert len(cases) == 1
    assert cases[0].expected_source == "a.pdf"


def test_load_test_cases_reports_bad_line(tmp_path) -> None:
    file = tmp_path / "cases.jsonl"
    good = json.dumps({"question": "Q?", "ground_truth": "A.", "expected_source": "a.pdf"})
    file.write_text(good + "\nnot valid json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        load_test_cases(file)


def test_real_test_cases_file_is_valid() -> None:
    cases = load_test_cases()
    assert len(cases) >= 25

    questions = [case.question for case in cases]
    assert len(questions) == len(set(questions)), "Duplicate questions found"

    for case in cases:
        assert case.question.strip()
        assert case.ground_truth.strip()
        assert case.expected_source in KNOWN_DOCUMENTS