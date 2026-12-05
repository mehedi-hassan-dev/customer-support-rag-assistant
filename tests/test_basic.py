from langchain_core.documents import Document
from app import config
from app.ingestion import clean_text, get_document_type, split_documents, get_file_hash
import pytest
from app.retriever import build_result, distance_to_similarity
from app import rag_chain
from app.prompts import format_context
from app.rag_chain import (
    ChatAnswer,
    LLMAnswer,
    SourceInfo,
    build_sources,
    format_answer_with_sources,
)
from app.retriever import RetrievalResult, RetrievedChunk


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