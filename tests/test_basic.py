from app import config
from app.ingestion import clean_text, get_document_type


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