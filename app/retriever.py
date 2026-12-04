"""Retriever: find the most relevant chunks for a user question."""

import sys
from dataclasses import dataclass, field

from langchain_core.documents import Document

from app import config
from app.ingestion import get_vector_store


@dataclass
class RetrievedChunk:
    """One chunk returned from the vector database."""

    text: str
    source: str
    page: int
    chunk_id: str
    score: float  # similarity: 0.0 (no match) to 1.0 (perfect match)

    def snippet(self, max_chars: int = 150) -> str:
        """Return a short one-line preview of the chunk text."""
        one_line = " ".join(self.text.split())
        if len(one_line) <= max_chars:
            return one_line
        return one_line[:max_chars].rstrip() + "..."


@dataclass
class RetrievalResult:
    """Result of one retrieval call."""

    question: str
    chunks: list[RetrievedChunk] = field(default_factory=list)
    best_score: float = 0.0  # best similarity found (even if below threshold)

    @property
    def found(self) -> bool:
        """True if at least one chunk passed the similarity threshold."""
        return len(self.chunks) > 0


def distance_to_similarity(distance: float) -> float:
    """Convert Chroma cosine distance into similarity (0.0 to 1.0)."""
    return max(0.0, min(1.0, 1.0 - distance))


def build_result(
    question: str,
    raw_results: list[tuple[Document, float]],
    threshold: float = config.SIMILARITY_THRESHOLD,
) -> RetrievalResult:
    """Turn raw Chroma results into a RetrievalResult.

    Chunks with similarity below the threshold are dropped.
    """
    chunks: list[RetrievedChunk] = []
    best_score = 0.0

    for document, distance in raw_results:
        score = distance_to_similarity(distance)
        best_score = max(best_score, score)
        if score < threshold:
            continue
        chunks.append(
            RetrievedChunk(
                text=document.page_content,
                source=str(document.metadata.get("source", "unknown")),
                page=int(document.metadata.get("page", 0)),
                chunk_id=str(document.metadata.get("chunk_id", "")),
                score=score,
            )
        )

    chunks.sort(key=lambda chunk: chunk.score, reverse=True)
    return RetrievalResult(question=question, chunks=chunks, best_score=best_score)


def retrieve(
    question: str,
    top_k: int = config.TOP_K,
    threshold: float = config.SIMILARITY_THRESHOLD,
) -> RetrievalResult:
    """Search ChromaDB and return the most relevant chunks for a question."""
    question = question.strip()
    if not question:
        raise ValueError("Question cannot be empty.")

    store = get_vector_store()
    raw_results = store.similarity_search_with_score(question, k=top_k)
    return build_result(question, raw_results, threshold)


DEFAULT_TEST_QUESTIONS: list[str] = [
    # Questions that should be answerable from ShopMate documents
    "Can I return a damaged item?",
    "How long does the refund take?",
    "How long does standard shipping take?",
    "What does the warranty cover?",
    "Which payment methods are accepted?",
    "How can I reset my password?",
    "When should a ticket be escalated?",
    # Questions that are NOT in the documents
    "What is the capital of France?",
    "How do I bake a chocolate cake?",
    "Who won the football world cup?",
]


if __name__ == "__main__":
    # Usage:
    #   uv run python -m app.retriever                      -> run default test questions
    #   uv run python -m app.retriever "your question"      -> test one question
    questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else DEFAULT_TEST_QUESTIONS

    print(f"Threshold: {config.SIMILARITY_THRESHOLD} | Top K: {config.TOP_K}\n")

    for user_question in questions:
        result = retrieve(user_question)
        status = "FOUND" if result.found else "NOT FOUND"
        print(f"Q: {user_question}")
        print(f"   best similarity: {result.best_score:.3f} -> {status}")
        for chunk in result.chunks:
            print(f"   - {chunk.score:.3f} | {chunk.source} | page {chunk.page}")
            print(f"     {chunk.snippet()}")
        print()