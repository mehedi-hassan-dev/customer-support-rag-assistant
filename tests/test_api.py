"""Tests for the FastAPI backend (no real Groq or database calls)."""

import pytest
from fastapi.testclient import TestClient

from app import api, config
from app.rag_chain import ChatAnswer, ChatMessage, RagError, SourceInfo

client = TestClient(api.app)


@pytest.fixture(autouse=True)
def fake_api_key(monkeypatch) -> None:
    """Every test starts with a fake API key (never a real one)."""
    monkeypatch.setenv("GROQ_API_KEY", "test-key")


def _answer(question: str, history: list[ChatMessage] | None = None) -> ChatAnswer:
    return ChatAnswer(
        answer="Yes. Damaged items can be returned within 7 days of delivery.",
        sources=[
            SourceInfo(
                document="return_and_refund_policy.pdf",
                page=1,
                snippet="Damaged, defective, or incorrect items may be returned...",
            )
        ],
        searched_question="internal field that must not be exposed",
    )


def test_health_is_ok_and_hides_the_key() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["groq_api_key_configured"] is True
    assert "test-key" not in response.text


def test_chat_returns_answer_and_sources(monkeypatch) -> None:
    monkeypatch.setattr(api, "answer_question", _answer)
    response = client.post("/chat", json={"question": "Can I return a damaged item?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"].startswith("Yes.")
    assert body["sources"][0]["document"] == "return_and_refund_policy.pdf"
    assert body["sources"][0]["page"] == 1
    assert "searched_question" not in body


def test_chat_without_api_key_returns_503(monkeypatch) -> None:
    def must_not_run(*_args, **_kwargs) -> None:
        raise AssertionError("answer_question must not run without an API key")

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(api, "answer_question", must_not_run)
    response = client.post("/chat", json={"question": "Hello?"})
    assert response.status_code == 503
    assert "GROQ_API_KEY" in response.json()["detail"]


def test_chat_rejects_empty_question() -> None:
    assert client.post("/chat", json={"question": ""}).status_code == 422


def test_chat_rejects_blank_question() -> None:
    assert client.post("/chat", json={"question": "    "}).status_code == 422


def test_chat_rejects_too_long_question() -> None:
    too_long = "x" * (config.MAX_QUESTION_LENGTH + 1)
    assert client.post("/chat", json={"question": too_long}).status_code == 422


def test_chat_forwards_history(monkeypatch) -> None:
    received: dict[str, object] = {}

    def capture(question: str, history: list[ChatMessage] | None = None) -> ChatAnswer:
        received["question"] = question
        received["history"] = history
        return _answer(question, history)

    monkeypatch.setattr(api, "answer_question", capture)
    payload = {
        "question": "What about after 10 days?",
        "history": [
            {"role": "user", "content": "Can I return a damaged item?"},
            {"role": "assistant", "content": "Yes, within 7 days."},
        ],
    }
    assert client.post("/chat", json=payload).status_code == 200
    assert received["question"] == "What about after 10 days?"
    assert len(received["history"]) == 2
    assert received["history"][0].role == "user"


def test_model_failure_returns_502_without_details(monkeypatch) -> None:
    def fail(*_args, **_kwargs) -> None:
        raise RagError("secret internal detail")

    monkeypatch.setattr(api, "answer_question", fail)
    response = client.post("/chat", json={"question": "Hello?"})
    assert response.status_code == 502
    assert "secret internal detail" not in response.text


def test_unexpected_error_returns_500_without_details(monkeypatch) -> None:
    def crash(*_args, **_kwargs) -> None:
        raise RuntimeError("boom with internal path /home/user/x")

    monkeypatch.setattr(api, "answer_question", crash)
    response = client.post("/chat", json={"question": "Hello?"})
    assert response.status_code == 500
    assert "boom" not in response.text