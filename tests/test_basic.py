from langchain_core.documents import Document
from app import config
from app.ingestion import clean_text, get_document_type, split_documents, get_file_hash
import pytest
from app.retriever import build_result, distance_to_similarity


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