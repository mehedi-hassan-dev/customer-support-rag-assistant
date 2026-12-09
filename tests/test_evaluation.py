"""Tests for evaluation helpers (no Groq, RAGAS or database calls)."""

import json

import pytest

from app import evaluation
from app.evaluation import (
    EvalCase,
    EvaluationStopped,
    append_jsonl,
    average_scores,
    generate_rag_outputs,
    load_test_cases,
    read_jsonl,
)
from app.ingestion import DOCUMENT_TYPES
from app.rag_chain import ChatAnswer, RagError
from app.retriever import RetrievalResult, RetrievedChunk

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


def test_average_scores_ignores_missing_values() -> None:
    rows = [
        {"scores": {"faithfulness": 1.0, "answer_relevancy": 0.5}},
        {"scores": {"faithfulness": 0.5, "answer_relevancy": None}},
    ]
    assert average_scores(rows) == {"faithfulness": 0.75, "answer_relevancy": 0.5}


def test_jsonl_roundtrip_keeps_unicode(tmp_path) -> None:
    file = tmp_path / "rows.jsonl"
    assert read_jsonl(file) == []  # missing file gives an empty list
    append_jsonl(file, [{"text": "5–7 business days"}])
    append_jsonl(file, [{"text": "second"}])
    rows = read_jsonl(file)
    assert [row["text"] for row in rows] == ["5–7 business days", "second"]


def _fake_retrieval(question: str) -> RetrievalResult:
    chunk = RetrievedChunk(
        text="Damaged items can be returned within 7 days.",
        source="return_and_refund_policy.pdf",
        page=1,
        chunk_id="return_and_refund_policy-p1-c0",
        score=0.8,
    )
    return RetrievalResult(question=question, chunks=[chunk], best_score=0.8)


def _cases() -> list[EvalCase]:
    return [
        EvalCase(question="Q1?", ground_truth="A1", expected_source="a.pdf"),
        EvalCase(question="Q2?", ground_truth="A2", expected_source="a.pdf"),
    ]


def test_generate_rag_outputs_saves_and_reuses_cache(monkeypatch, tmp_path) -> None:
    calls: list[str] = []

    def fake_generate(question: str, _retrieval: RetrievalResult) -> ChatAnswer:
        calls.append(question)
        return ChatAnswer(answer="Yes.")

    monkeypatch.setattr(evaluation, "retrieve", _fake_retrieval)
    monkeypatch.setattr(evaluation, "generate_answer", fake_generate)
    cache = tmp_path / "outputs.jsonl"

    records = generate_rag_outputs(_cases(), cache_path=cache, pause_seconds=0)
    assert calls == ["Q1?", "Q2?"]
    assert records[0]["answer"] == "Yes."
    assert records[0]["contexts"] == ["Damaged items can be returned within 7 days."]

    calls.clear()
    again = generate_rag_outputs(_cases(), cache_path=cache, pause_seconds=0)
    assert calls == []  # everything came from the cache
    assert len(again) == 2


def test_generate_rag_outputs_stops_on_model_error(monkeypatch, tmp_path) -> None:
    def flaky(question: str, _retrieval: RetrievalResult) -> ChatAnswer:
        if question == "Q2?":
            raise RagError("rate limit")
        return ChatAnswer(answer="Yes.")

    monkeypatch.setattr(evaluation, "retrieve", _fake_retrieval)
    monkeypatch.setattr(evaluation, "generate_answer", flaky)
    cache = tmp_path / "outputs.jsonl"

    with pytest.raises(EvaluationStopped, match="question 2"):
        generate_rag_outputs(_cases(), cache_path=cache, pause_seconds=0)
    assert len(read_jsonl(cache)) == 1  # progress before the error is saved