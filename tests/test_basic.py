from langchain_core.documents import Document
from app import config
import pytest
from app.retriever import build_result, distance_to_similarity
from app import rag_chain
from app.prompts import format_context
from app.retriever import RetrievalResult, RetrievedChunk
from app.rag_chain import (
    ChatAnswer,
    ChatMessage,
    LLMAnswer,
    SourceInfo,
    build_sources,
    format_answer_with_sources,
    format_history,
    looks_account_specific,
    trim_history,
    is_clearly_account_specific,
)
from app.ingestion import (
    UploadError,
    clean_text,
    get_document_type,
    split_documents,
    get_file_hash,
    validate_upload
)



def test_chunk_settings() -> None:
    assert config.CHUNK_SIZE == 500
    assert config.CHUNK_OVERLAP == 80
    assert config.CHUNK_OVERLAP < config.CHUNK_SIZE


def test_top_k_is_four() -> None:
    assert config.TOP_K == 4


def test_max_file_size_is_10_mb() -> None:
    assert config.MAX_FILE_SIZE_BYTES == 10 * 1024 * 1024


def test_not_found_message() -> None:
    assert "could not find" in config.NOT_FOUND_MESSAGE


def test_clean_text_removes_extra_spaces() -> None:
    assert clean_text("Hello     world") == "Hello world"


def test_clean_text_limits_blank_lines() -> None:
    assert clean_text("A\n\n\n\n\nB") == "A\n\nB"


def test_clean_text_strips_line_edges() -> None:
    assert clean_text("  Hello  \n  World  ") == "Hello\nWorld"


def test_document_type_known_file() -> None:
    assert get_document_type("return_and_refund_policy.pdf") == "return_policy"


def test_document_type_unknown_file() -> None:
    assert get_document_type("random_notes.pdf") == "general"


def _sample_page(text: str) -> Document:
    return Document(
        page_content=text,
        metadata={
            "source": "return_and_refund_policy.pdf",
            "page": 1,
            "document_type": "return_policy",
        },
    )


def test_short_text_becomes_one_chunk() -> None:
    chunks = split_documents([_sample_page("Returns are allowed within 7 days.")])
    assert len(chunks) == 1
    assert chunks[0].metadata["chunk_id"] == "return_and_refund_policy-p1-c0"
    assert chunks[0].metadata["page"] == 1


def test_long_text_is_split_and_respects_chunk_size() -> None:
    long_text = "Refunds take five business days. " * 60
    chunks = split_documents([_sample_page(long_text)])
    assert len(chunks) > 1
    assert all(len(c.page_content) <= config.CHUNK_SIZE for c in chunks)


def test_chunk_ids_are_unique_and_keep_metadata() -> None:
    long_text = "Refunds take five business days. " * 60
    chunks = split_documents([_sample_page(long_text)])
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))
    assert all(c.metadata["source"] == "return_and_refund_policy.pdf" for c in chunks)
    assert all(c.metadata["document_type"] == "return_policy" for c in chunks)


def test_same_file_content_gives_same_hash(tmp_path) -> None:
    file_a = tmp_path / "a.pdf"
    file_b = tmp_path / "b.pdf"
    file_a.write_bytes(b"same content")
    file_b.write_bytes(b"same content")
    assert get_file_hash(file_a) == get_file_hash(file_b)


def test_different_file_content_gives_different_hash(tmp_path) -> None:
    file_a = tmp_path / "a.pdf"
    file_b = tmp_path / "b.pdf"
    file_a.write_bytes(b"content one")
    file_b.write_bytes(b"content two")
    assert get_file_hash(file_a) != get_file_hash(file_b)


def test_distance_to_similarity() -> None:
    assert distance_to_similarity(0.2) == pytest.approx(0.8)
    assert distance_to_similarity(0.0) == pytest.approx(1.0)
    assert distance_to_similarity(1.5) == 0.0  # never below 0


def _raw(distance: float, page: int = 1) -> tuple[Document, float]:
    doc = Document(
        page_content="Damaged items can be returned within 7 days.",
        metadata={
            "source": "return_and_refund_policy.pdf",
            "page": page,
            "chunk_id": f"return_and_refund_policy-p{page}-c0",
        },
    )
    return doc, distance


def test_build_result_keeps_relevant_chunks() -> None:
    result = build_result("question", [_raw(0.2)], threshold=0.25)
    assert result.found
    assert result.chunks[0].source == "return_and_refund_policy.pdf"
    assert result.chunks[0].page == 1
    assert result.best_score == pytest.approx(0.8)


def test_build_result_drops_low_similarity_chunks() -> None:
    result = build_result("question", [_raw(0.9)], threshold=0.25)
    assert not result.found
    assert result.chunks == []
    assert result.best_score == pytest.approx(0.1)


def test_build_result_sorts_best_first() -> None:
    result = build_result("question", [_raw(0.5, 1), _raw(0.1, 2)], threshold=0.25)
    assert [chunk.page for chunk in result.chunks] == [2, 1]


def _chunk(page: int = 1) -> RetrievedChunk:
    return RetrievedChunk(
        text="Returns must be requested within 7 days of delivery.",
        source="return_and_refund_policy.pdf",
        page=page,
        chunk_id=f"return_and_refund_policy-p{page}-c0",
        score=0.8,
    )


class _FakeChain:
    """A fake chain so tests never call the real Groq API."""

    def __init__(self, reply: LLMAnswer) -> None:
        self.reply = reply

    def invoke(self, _inputs: dict[str, str]) -> LLMAnswer:
        return self.reply


def test_format_context_numbers_chunks() -> None:
    context = format_context([_chunk(1), _chunk(2)])
    assert "[1] Source: return_and_refund_policy.pdf, page 1" in context
    assert "[2] Source: return_and_refund_policy.pdf, page 2" in context


def test_build_sources_ignores_invalid_numbers_and_duplicates() -> None:
    sources = build_sources([_chunk(1)], [1, 1, 5, 0])
    assert len(sources) == 1
    assert sources[0].document == "return_and_refund_policy.pdf"
    assert sources[0].page == 1


def test_format_answer_with_sources() -> None:
    answer = ChatAnswer(
        answer="Yes.",
        sources=[SourceInfo(document="a.pdf", page=1, snippet="text")],
    )
    assert format_answer_with_sources(answer) == "Yes.\n\nSources:\n- a.pdf, page 1"


def test_no_chunks_returns_not_found_without_calling_llm(monkeypatch) -> None:
    def fail() -> None:
        raise AssertionError("The LLM must not be called when nothing is found")

    monkeypatch.setattr(rag_chain, "get_chain", fail)
    result = rag_chain.generate_answer("question", RetrievalResult(question="question"))
    assert result.answer == config.NOT_FOUND_MESSAGE
    assert result.sources == []


def test_model_not_found_returns_fixed_message(monkeypatch) -> None:
    reply = LLMAnswer(status="not_found", answer="I think maybe...")
    monkeypatch.setattr(rag_chain, "get_chain", lambda: _FakeChain(reply))
    retrieval = RetrievalResult(question="q", chunks=[_chunk()], best_score=0.8)
    result = rag_chain.generate_answer("q", retrieval)
    assert result.answer == config.NOT_FOUND_MESSAGE
    assert result.sources == []


def test_account_specific_returns_fixed_message(monkeypatch) -> None:
    reply = LLMAnswer(status="account_specific", answer="Your order is late.")
    monkeypatch.setattr(rag_chain, "get_chain", lambda: _FakeChain(reply))
    retrieval = RetrievalResult(question="q", chunks=[_chunk()], best_score=0.8)
    result = rag_chain.generate_answer("q", retrieval)
    assert result.answer == config.ACCOUNT_SPECIFIC_MESSAGE
    assert result.sources == []


def test_answered_reply_gets_sources(monkeypatch) -> None:
    reply = LLMAnswer(
        status="answered",
        answer="Returns must be requested within 7 days.",
        used_context_numbers=[1],
    )
    monkeypatch.setattr(rag_chain, "get_chain", lambda: _FakeChain(reply))
    retrieval = RetrievalResult(question="q", chunks=[_chunk(1)], best_score=0.8)
    result = rag_chain.generate_answer("q", retrieval)
    assert result.answer == "Returns must be requested within 7 days."
    assert result.sources[0].document == "return_and_refund_policy.pdf"
    assert result.sources[0].page == 1


def test_looks_account_specific_detects_order_questions() -> None:
    assert looks_account_specific("Where is my order #12345?")
    assert looks_account_specific("Can you track my package?")
    assert looks_account_specific("What is my order number status?")


def test_looks_account_specific_ignores_general_questions() -> None:
    assert not looks_account_specific("What is the capital of France?")
    assert not looks_account_specific("Do you offer gift wrapping?")
    assert not looks_account_specific("How long does standard shipping take?")


def test_no_chunks_account_question_gets_account_message() -> None:
    question = "Where is my order #12345?"
    result = rag_chain.generate_answer(question, RetrievalResult(question=question))
    assert result.answer == config.ACCOUNT_SPECIFIC_MESSAGE
    assert result.sources == []


def test_trim_history_keeps_last_messages() -> None:
    messages = [
        ChatMessage(role="user" if i % 2 == 0 else "assistant", content=f"m{i}")
        for i in range(10)
    ]
    trimmed = trim_history(messages)
    assert len(trimmed) == config.MAX_HISTORY_MESSAGES
    assert trimmed[-1].content == "m9"


def test_format_history_text() -> None:
    assert format_history([]) == "(none)"
    text = format_history(
        [
            ChatMessage(role="user", content="Can I return a damaged item?"),
            ChatMessage(role="assistant", content="Yes, within 7 days."),
        ]
    )
    assert text == (
        "Customer: Can I return a damaged item?\nAssistant: Yes, within 7 days."
    )


def test_rewrite_falls_back_when_model_fails(monkeypatch) -> None:
    def broken_llm() -> None:
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(rag_chain, "get_llm", broken_llm)
    history = [ChatMessage(role="user", content="Can I return a damaged item?")]
    assert rag_chain.rewrite_question("How long does it take?", history) == (
        "How long does it take?"
    )


def test_rewrite_skipped_without_history(monkeypatch) -> None:
    def fail() -> None:
        raise AssertionError("The model must not be called without history")

    monkeypatch.setattr(rag_chain, "get_llm", fail)
    assert rag_chain.rewrite_question("Any question?", []) == "Any question?"


def test_answer_question_uses_rewritten_question_for_retrieval(monkeypatch) -> None:
    searched: list[str] = []

    def fake_retrieve(question: str) -> RetrievalResult:
        searched.append(question)
        return RetrievalResult(question=question)

    monkeypatch.setattr(
        rag_chain, "rewrite_question", lambda question, history: "standalone question"
    )
    monkeypatch.setattr(rag_chain, "retrieve", fake_retrieve)

    history = [ChatMessage(role="user", content="Can I return a damaged item?")]
    result = rag_chain.answer_question("What about the refund?", history)
    assert searched == ["standalone question"]
    assert result.answer == config.NOT_FOUND_MESSAGE


def test_clear_account_questions_are_detected() -> None:
    assert is_clearly_account_specific("Where is my order #12345?")
    assert is_clearly_account_specific("What is the status of my refund?")
    assert is_clearly_account_specific("Order number 98765 has not arrived")


def test_general_policy_questions_are_not_blocked() -> None:
    assert not is_clearly_account_specific("Can I return my order after 10 days?")
    assert not is_clearly_account_specific("How do I track my order?")
    assert not is_clearly_account_specific("How do I delete my account?")


def test_clear_account_question_refused_even_with_chunks(monkeypatch) -> None:
    def fail() -> None:
        raise AssertionError("The model must not be called for account questions")

    monkeypatch.setattr(rag_chain, "get_chain", fail)
    retrieval = RetrievalResult(question="q", chunks=[_chunk()], best_score=0.8)
    result = rag_chain.generate_answer("Where is my order #12345?", retrieval)
    assert result.answer == config.ACCOUNT_SPECIFIC_MESSAGE
    assert result.sources == []


VALID_PDF_BYTES = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n"


def test_validate_upload_accepts_valid_pdf() -> None:
    assert validate_upload("policy.pdf", VALID_PDF_BYTES) == "policy.pdf"


def test_validate_upload_removes_folder_parts() -> None:
    assert validate_upload("../../evil.pdf", VALID_PDF_BYTES) == "evil.pdf"


def test_validate_upload_rejects_wrong_extension() -> None:
    with pytest.raises(UploadError, match="Only PDF"):
        validate_upload("notes.txt", VALID_PDF_BYTES)


def test_validate_upload_rejects_empty_file() -> None:
    with pytest.raises(UploadError, match="empty"):
        validate_upload("policy.pdf", b"")


def test_validate_upload_rejects_large_file() -> None:
    too_big = b"%PDF-" + b"0" * config.MAX_FILE_SIZE_BYTES
    with pytest.raises(UploadError, match="too large"):
        validate_upload("policy.pdf", too_big)


def test_validate_upload_rejects_fake_pdf() -> None:
    with pytest.raises(UploadError, match="valid PDF"):
        validate_upload("policy.pdf", b"this is just plain text")