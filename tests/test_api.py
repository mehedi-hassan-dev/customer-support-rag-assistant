"""Tests for the FastAPI backend (no real Groq or database calls)."""

import json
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


VALID_PDF_BYTES = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n"


def _upload(name: str, content: bytes, content_type: str = "application/pdf"):
    return client.post(
        "/documents/upload", files={"file": (name, content, content_type)}
    )


def test_upload_pdf_success(monkeypatch) -> None:
    monkeypatch.setattr(
        api,
        "ingest_uploaded_pdf",
        lambda name, content: {"source": name, "status": "indexed", "chunks": 3},
    )
    response = _upload("policy.pdf", VALID_PDF_BYTES)
    assert response.status_code == 200
    body = response.json()
    assert body["document"] == "policy.pdf"
    assert body["status"] == "indexed"
    assert body["chunks"] == 3


def test_upload_rejects_wrong_file_type() -> None:
    response = _upload("notes.txt", b"hello", "text/plain")
    assert response.status_code == 400
    assert "Only PDF" in response.json()["detail"]


def test_upload_rejects_fake_pdf() -> None:
    response = _upload("fake.pdf", b"this is plain text")
    assert response.status_code == 400
    assert "valid PDF" in response.json()["detail"]


def test_upload_rejects_large_file() -> None:
    too_big = b"%PDF-" + b"0" * config.MAX_FILE_SIZE_BYTES
    response = _upload("big.pdf", too_big)
    assert response.status_code == 413


def test_upload_without_file_returns_422() -> None:
    assert client.post("/documents/upload").status_code == 422


def test_upload_unreadable_pdf_returns_400(monkeypatch) -> None:
    def unreadable(_name: str, _content: bytes) -> None:
        raise ValueError("internal parser detail")

    monkeypatch.setattr(api, "ingest_uploaded_pdf", unreadable)
    response = _upload("broken.pdf", VALID_PDF_BYTES)
    assert response.status_code == 400
    assert "internal parser detail" not in response.text


def test_upload_unexpected_error_returns_500(monkeypatch) -> None:
    def crash(_name: str, _content: bytes) -> None:
        raise RuntimeError("boom with internal path /home/user/x")

    monkeypatch.setattr(api, "ingest_uploaded_pdf", crash)
    response = _upload("policy.pdf", VALID_PDF_BYTES)
    assert response.status_code == 500
    assert "boom" not in response.text


def test_list_documents(monkeypatch) -> None:
    monkeypatch.setattr(
        api,
        "list_indexed_documents",
        lambda: {"return_and_refund_policy.pdf": 3, "warranty_policy.pdf": 4},
    )
    body = client.get("/documents").json()
    assert body["total_documents"] == 2
    assert body["total_chunks"] == 7
    assert body["documents"][0] == {"name": "return_and_refund_policy.pdf", "chunks": 3}


def test_list_documents_when_empty(monkeypatch) -> None:
    monkeypatch.setattr(api, "list_indexed_documents", lambda: {})
    body = client.get("/documents").json()
    assert body == {"documents": [], "total_documents": 0, "total_chunks": 0}


def test_feedback_is_saved_to_file(monkeypatch, tmp_path) -> None:
    feedback_file = tmp_path / "feedback.jsonl"
    monkeypatch.setattr(config, "FEEDBACK_FILE", feedback_file)
    payload = {
        "rating": "thumbs_up",
        "question": "Can I return a damaged item?",
        "answer": "Yes, within 7 days.",
    }
    assert client.post("/feedback", json=payload).status_code == 200
    assert client.post("/feedback", json={**payload, "rating": "thumbs_down"}).status_code == 200

    lines = feedback_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["rating"] == "thumbs_up"
    assert first["question"] == "Can I return a damaged item?"
    assert "timestamp" in first


def test_feedback_rejects_invalid_rating() -> None:
    payload = {"rating": "great", "question": "Q?", "answer": "A."}
    assert client.post("/feedback", json=payload).status_code == 422


def test_feedback_requires_question() -> None:
    payload = {"rating": "thumbs_up", "answer": "A."}
    assert client.post("/feedback", json=payload).status_code == 422


def test_feedback_write_error_returns_500(monkeypatch, tmp_path) -> None:
    # A folder instead of a file makes writing fail
    monkeypatch.setattr(config, "FEEDBACK_FILE", tmp_path)
    payload = {"rating": "thumbs_up", "question": "Q?", "answer": "A."}
    response = client.post("/feedback", json=payload)
    assert response.status_code == 500
    assert str(tmp_path) not in response.text