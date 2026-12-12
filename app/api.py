"""FastAPI backend for the ShopMate Customer Support Assistant.

Run with:  uv run uvicorn app.api:app --port 8000
"""

import json
import logging
import threading
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Literal

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field, field_validator

from app import config
from app.ingestion import (
    UploadError,
    get_vector_store,
    ingest_uploaded_pdf,
    list_indexed_documents,
)
from app.rag_chain import (
    ChatMessage,
    RagError,
    SourceInfo,
    answer_question,
    safe_error_text,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

API_VERSION = "0.1.0"

# Prevents two requests from writing to the feedback file at the same moment
_feedback_lock = threading.Lock()


# ---------- Request and response models ----------
class HistoryMessage(BaseModel):
    """One earlier message sent by the client (optional)."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    """Body of POST /chat."""

    question: str = Field(min_length=1, max_length=config.MAX_QUESTION_LENGTH)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=10)

    model_config = {
        "json_schema_extra": {
            "examples": [{"question": "Can I return a damaged item?"}]
        }
    }

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question cannot be blank.")
        return value


class ChatResponse(BaseModel):
    """Response of POST /chat."""

    answer: str
    sources: list[SourceInfo] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Response of GET /health."""

    status: Literal["ok"]
    version: str
    model: str
    groq_api_key_configured: bool


class UploadResponse(BaseModel):
    """Response of POST /documents/upload."""

    document: str
    status: Literal["indexed", "updated", "skipped"]
    chunks: int
    message: str


class DocumentInfo(BaseModel):
    """One indexed document."""

    name: str
    chunks: int


class DocumentsResponse(BaseModel):
    """Response of GET /documents."""

    documents: list[DocumentInfo]
    total_documents: int
    total_chunks: int


class FeedbackRequest(BaseModel):
    """Body of POST /feedback."""

    rating: Literal["thumbs_up", "thumbs_down"]
    question: str = Field(min_length=1, max_length=config.MAX_QUESTION_LENGTH)
    answer: str = Field(min_length=1, max_length=4000)
    comment: str | None = Field(default=None, max_length=500)

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "rating": "thumbs_up",
                    "question": "Can I return a damaged item?",
                    "answer": "Yes. Damaged items can be returned within 7 days.",
                }
            ]
        }
    }


class FeedbackResponse(BaseModel):
    """Response of POST /feedback."""

    status: Literal["saved"]


UPLOAD_MESSAGES = {
    "indexed": "Document processed and added to the knowledge base.",
    "updated": "The file content changed, so the document was re-indexed.",
    "skipped": "This document was already indexed. Nothing changed.",
}


# ---------- App setup ----------
@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load the embedding model and vector database when the server starts."""
    try:
        get_vector_store()
        logger.info("Embedding model and vector database are ready.")
    except Exception as exc:      # noqa: BLE001
        logger.error(
            "Warm-up failed (%s). Models will load on the first request.",
            type(exc).__name__,
        )
    yield


app = FastAPI(
    title="ShopMate Customer Support Knowledge Assistant",
    description="A RAG API that answers customer-support questions from ShopMate documents.",
    version=API_VERSION,
    lifespan=lifespan,
)


def api_key_configured() -> bool:
    """Return True if GROQ_API_KEY is set (the key itself is never exposed)."""
    try:
        config.get_groq_api_key()
    except RuntimeError:
        return False
    return True


def save_feedback(feedback: FeedbackRequest) -> None:
    """Append one feedback record as a JSON line in data/feedback.jsonl."""
    record = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        **feedback.model_dump(),
    }
    config.FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with _feedback_lock, open(config.FEEDBACK_FILE, "a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------- Endpoints ----------
@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Check that the server is running."""
    return HealthResponse(
        status="ok",
        version=API_VERSION,
        model=config.GROQ_MODEL,
        groq_api_key_configured=api_key_configured(),
    )


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Answer a question using the indexed ShopMate documents."""
    if not api_key_configured():
        raise HTTPException(
            status_code=503,
            detail="The server is missing its GROQ_API_KEY. Please contact the administrator.",
        )

    history = [
        ChatMessage(role=item.role, content=item.content) for item in request.history
    ]

    try:
        result = answer_question(request.question, history)
    except RagError:
        raise HTTPException(
            status_code=502,
            detail="The language model service is not available right now. Please try again.",
        ) from None
    except Exception as exc:      # noqa: BLE001
        logger.error(
            "Unexpected error in /chat: %s: %s",
            type(exc).__name__,
            safe_error_text(exc),
        )
        raise HTTPException(
            status_code=500, detail="Internal server error."
        ) from None

    return ChatResponse(answer=result.answer, sources=result.sources)


@app.post("/documents/upload", response_model=UploadResponse)
def upload_document(file: UploadFile) -> UploadResponse:
    """Upload a PDF (max 10 MB), then process and index it."""
    # Read at most one byte more than the limit, so huge files are not fully loaded
    content = file.file.read(config.MAX_FILE_SIZE_BYTES + 1)
    if len(content) > config.MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"The file is too large. Maximum size is {config.MAX_FILE_SIZE_MB} MB.",
        )

    try:
        result = ingest_uploaded_pdf(file.filename or "", content)
    except UploadError as error:
        raise HTTPException(status_code=400, detail=str(error)) from None
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="The PDF could not be read or has no readable text.",
        ) from None
    except Exception as exc:      # noqa: BLE001
        logger.error(
            "Unexpected error in /documents/upload: %s: %s",
            type(exc).__name__,
            safe_error_text(exc),
        )
        raise HTTPException(
            status_code=500, detail="Internal server error."
        ) from None

    status = str(result["status"])
    return UploadResponse(
        document=str(result["source"]),
        status=status,  # type: ignore[arg-type]
        chunks=int(result["chunks"]),
        message=UPLOAD_MESSAGES[status],
    )


@app.get("/documents", response_model=DocumentsResponse)
def list_documents() -> DocumentsResponse:
    """List indexed documents and their chunk counts."""
    try:
        counts = list_indexed_documents()
    except Exception as exc:      # noqa: BLE001
        logger.error(
            "Unexpected error in /documents: %s: %s",
            type(exc).__name__,
            safe_error_text(exc),
        )
        raise HTTPException(
            status_code=500, detail="Internal server error."
        ) from None

    return DocumentsResponse(
        documents=[DocumentInfo(name=name, chunks=count) for name, count in counts.items()],
        total_documents=len(counts),
        total_chunks=sum(counts.values()),
    )


@app.post("/feedback", response_model=FeedbackResponse)
def send_feedback(feedback: FeedbackRequest) -> FeedbackResponse:
    """Save a thumbs up or thumbs down for an answer (stored locally)."""
    try:
        save_feedback(feedback)
    except OSError as exc:
        logger.error("Could not save feedback: %s", type(exc).__name__)
        raise HTTPException(
            status_code=500, detail="Could not save feedback."
        ) from None
    return FeedbackResponse(status="saved")