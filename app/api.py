"""FastAPI backend for the ShopMate Customer Support Assistant.

Run with:  uv run uvicorn app.api:app --port 8000
"""

import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from app import config
from app.ingestion import get_vector_store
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


# ---------- App setup ----------
@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load the embedding model and vector database when the server starts."""
    try:
        get_vector_store()
        logger.info("Embedding model and vector database are ready.")
    except Exception as exc:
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
    except Exception as exc:
        logger.error(
            "Unexpected error in /chat: %s: %s",
            type(exc).__name__,
            safe_error_text(exc),
        )
        raise HTTPException(
            status_code=500, detail="Internal server error."
        ) from None

    return ChatResponse(answer=result.answer, sources=result.sources)