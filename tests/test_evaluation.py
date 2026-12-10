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
    score_with_ragas,
    select_cases,
    build_report,
    rate_score,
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


def test_select_cases_spreads_questions_across_documents() -> None:
    cases = [
        EvalCase(question=f"{doc}{i}?", ground_truth="A", expected_source=f"{doc}.pdf")
        for doc in ("a", "b", "c")
        for i in range(3)
    ]
    chosen = select_cases(cases, 4)
    assert len(chosen) == 4
    assert {case.expected_source for case in chosen} == {"a.pdf", "b.pdf", "c.pdf"}
    assert select_cases(cases, None) == cases
    assert select_cases(cases, 100) == cases


def _records() -> list[dict]:
    return [
        {
            "question": f"Q{i}?",
            "ground_truth": "A",
            "expected_source": "a.pdf",
            "answer": "Yes.",
            "contexts": ["some context"],
        }
        for i in (1, 2)
    ]


def _score_row(record: dict, answer_relevancy: float | None) -> dict:
    return {
        "question": record["question"],
        "ground_truth": record["ground_truth"],
        "expected_source": record["expected_source"],
        "answer": record["answer"],
        "scores": {"faithfulness": 0.9, "answer_relevancy": answer_relevancy},
    }


def test_score_with_ragas_saves_rows_and_resumes(monkeypatch, tmp_path) -> None:
    builds: list[int] = []
    batches: list[int] = []

    def fake_build() -> tuple:
        builds.append(1)
        return ("llm", "embeddings", [])

    def fake_batch(batch: list[dict], _components: tuple) -> list[dict]:
        batches.append(len(batch))
        return [_score_row(record, 0.8) for record in batch]

    monkeypatch.setattr(evaluation, "build_ragas_components", fake_build)
    monkeypatch.setattr(evaluation, "score_batch", fake_batch)
    scores_file = tmp_path / "scores.jsonl"

    rows = score_with_ragas(_records(), batch_size=1, pause_seconds=0, scores_path=scores_file)
    assert len(rows) == 2
    assert batches == [1, 1]
    assert len(read_jsonl(scores_file)) == 2

    again = score_with_ragas(_records(), batch_size=1, pause_seconds=0, scores_path=scores_file)
    assert len(again) == 2
    assert batches == [1, 1]  # nothing was scored again
    assert builds == [1]  # RAGAS was not even set up the second time


def test_score_with_ragas_stops_when_a_metric_fails_everywhere(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(evaluation, "build_ragas_components", lambda: ("l", "e", []))
    monkeypatch.setattr(
        evaluation,
        "score_batch",
        lambda batch, _components: [_score_row(record, None) for record in batch],
    )
    scores_file = tmp_path / "scores.jsonl"

    with pytest.raises(EvaluationStopped, match="answer_relevancy"):
        score_with_ragas(_records(), batch_size=2, pause_seconds=0, scores_path=scores_file)
    assert read_jsonl(scores_file) == []


def test_rate_score_words() -> None:
    assert rate_score(0.95) == "Strong"
    assert rate_score(0.85) == "Good"
    assert rate_score(0.75) == "Fair"
    assert rate_score(0.5) == "Needs work"
    assert rate_score(None) == "n/a"


def _report_rows() -> list[dict]:
    return [
        {
            "question": "Weak | question?",
            "expected_source": "a.pdf",
            "scores": {
                "faithfulness": 0.5,
                "answer_relevancy": 0.6,
                "context_precision": 0.7,
                "context_recall": 0.4,
            },
        },
        {
            "question": "Strong question?",
            "expected_source": "b.pdf",
            "scores": {
                "faithfulness": 1.0,
                "answer_relevancy": 1.0,
                "context_precision": 1.0,
                "context_recall": 1.0,
            },
        },
    ]


def test_build_report_contains_scores_weak_questions_and_tips() -> None:
    settings = {"chat_model": "m", "judge_model": "m", "chunk_size": 500}
    retrieval = {"top_k": 4, "hits": 2, "total_questions": 2,
                 "hit_rate": 1.0, "average_rank_of_hits": 1.0}
    text = build_report(_report_rows(), settings, retrieval, "2026-12-10")

    assert "# ShopMate Customer Support Assistant: Evaluation Report" in text
    assert "| Faithfulness | 0.75 | Fair |" in text
    assert "Weak \\| question?" in text  # pipe is escaped inside the table
    assert "**Context recall** (0.70)" in text  # lowest average metric
    assert "| Chunk size | 500 |" in text
    assert "## Retrieval check" in text
    assert "same model wrote the answers" in text  # chat model equals judge model


def test_build_report_without_retrieval_summary() -> None:
    text = build_report(_report_rows(), {}, None, "2026-12-10")
    assert "## Retrieval check" not in text
    assert "same model wrote the answers" not in text
    assert "n/a" in text  # missing settings show as n/a