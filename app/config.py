"""Central settings for the ShopMate Customer Support Assistant."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load variables from the .env file (if it exists)
load_dotenv()

# ---------- Paths ----------
BASE_DIR: Path = Path(__file__).resolve().parent.parent
RAW_DATA_DIR: Path = BASE_DIR / "data" / "raw"
CHROMA_DIR: Path = BASE_DIR / "data" / "chroma_db"
FEEDBACK_FILE: Path = BASE_DIR / "data" / "feedback.jsonl"
EVALUATION_DIR: Path = BASE_DIR / "evaluation"
TEST_CASES_FILE: Path = EVALUATION_DIR / "test_cases.jsonl"
RESULTS_DIR: Path = EVALUATION_DIR / "results"

# ---------- Models ----------
EMBEDDING_MODEL: str = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
# RAGAS judge model (defaults to the same model as the chat model)
EVAL_JUDGE_MODEL: str = os.getenv("EVAL_JUDGE_MODEL", GROQ_MODEL)
EVAL_JUDGE_MAX_TOKENS: int = 2048
GROQ_TEMPERATURE: float = 0.0       # 0 = most stable, least creative answers
GROQ_MAX_TOKENS: int = 500
GROQ_TIMEOUT_SECONDS: int = 30

# ---------- Chunking ----------
CHUNK_SIZE: int = 500
CHUNK_OVERLAP: int = 80

# ---------- Retrieval ----------
COLLECTION_NAME: str = "shopmate_support_docs"
TOP_K: int = int(os.getenv("TOP_K", "4"))
SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.30"))

# ---------- Conversation memory ----------
MAX_HISTORY_MESSAGES: int = 4

# ---------- Upload rules ----------
MAX_FILE_SIZE_MB: int = 10
MAX_FILE_SIZE_BYTES: int = MAX_FILE_SIZE_MB * 1024 * 1024
MAX_QUESTION_LENGTH: int = 500

# ---------- Fixed messages ----------
NOT_FOUND_MESSAGE: str = (
    "I could not find this information in the available support documents."
)
ACCOUNT_SPECIFIC_MESSAGE: str = (
    "I can't access personal account or order details. "
    "Please contact ShopMate support for help with your specific order or account."
)


def get_groq_api_key() -> str:
    """Return the Groq API key or raise a clear error if it is missing."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it to your .env file."
        )
    return api_key