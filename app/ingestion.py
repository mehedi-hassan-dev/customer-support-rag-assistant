"""PDF ingestion: load PDFs, clean, split, embed and store in ChromaDB."""
import shutil
import tempfile
import hashlib
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app import config

# Map file names to a simple document type (used later as metadata)
DOCUMENT_TYPES: dict[str, str] = {
    "return_and_refund_policy": "return_policy",
    "shipping_and_delivery_policy": "shipping_policy",
    "warranty_policy": "warranty_policy",
    "payment_and_billing_faq": "payment_faq",
    "account_and_security_faq": "account_faq",
    "product_catalog": "product_catalog",
    "support_escalation_guide": "escalation_guide",
}


# ---------- Text loading and cleaning ----------
def clean_text(text: str) -> str:
    """Remove extra whitespace but keep paragraph breaks."""
    text = text.replace("\x00", " ")           # remove null characters
    text = text.replace("\r\n", "\n")          # normalize line endings
    text = re.sub(r"[ \t]+", " ", text)        # many spaces/tabs -> one space
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)     # max one blank line
    return text.strip()


def get_document_type(file_name: str) -> str:
    """Return the document type based on the file name."""
    return DOCUMENT_TYPES.get(Path(file_name).stem, "general")


def load_pdf(pdf_path: Path) -> list[Document]:
    """Read a PDF and return one Document per non-empty page.

    Each Document has this metadata:
    - source: PDF file name
    - page: page number (starts from 1)
    - document_type: simple category of the document
    """
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"File not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Only PDF files are supported: {pdf_path.name}")

    try:
        reader = PdfReader(str(pdf_path))
    except PdfReadError as exc:
        raise ValueError(f"Could not read PDF: {pdf_path.name}") from exc

    if reader.is_encrypted:
        raise ValueError(f"Encrypted PDF is not supported: {pdf_path.name}")

    documents: list[Document] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if not text:
            continue  # skip empty pages (for example, scanned images)
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": pdf_path.name,
                    "page": page_number,
                    "document_type": get_document_type(pdf_path.name),
                },
            )
        )

    return documents


# ---------- Chunking ----------
def split_documents(documents: list[Document]) -> list[Document]:
    """Split page Documents into smaller chunks and add chunk IDs.

    Chunk size and overlap come from app/config.py.
    Each chunk keeps its page metadata and gets:
    - chunk_index: position of the chunk inside its page (starts from 0)
    - chunk_id: unique ID like 'return_and_refund_policy-p1-c0'
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    counters: dict[tuple[str, int], int] = {}
    for chunk in chunks:
        source = str(chunk.metadata["source"])
        page = int(chunk.metadata["page"])
        index = counters.get((source, page), 0)
        counters[(source, page)] = index + 1

        chunk.metadata["chunk_index"] = index
        chunk.metadata["chunk_id"] = f"{Path(source).stem}-p{page}-c{index}"

    return chunks


def process_pdf(pdf_path: Path) -> list[Document]:
    """Load a PDF and return its chunks (load -> clean -> split)."""
    pages = load_pdf(pdf_path)
    return split_documents(pages)


# ---------- Embeddings and vector store ----------
@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Load the local embedding model once (CPU only)."""
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=1)
def get_vector_store() -> Chroma:
    """Open (or create) the ChromaDB collection stored on disk."""
    config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(config.CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )


def get_file_hash(pdf_path: Path) -> str:
    """Return the SHA-256 hash of a file (its unique fingerprint)."""
    sha256 = hashlib.sha256()
    with open(pdf_path, "rb") as file:
        for block in iter(lambda: file.read(8192), b""):
            sha256.update(block)
    return sha256.hexdigest()


def index_pdf(pdf_path: Path) -> dict[str, str | int]:
    """Index one PDF into ChromaDB without creating duplicates.

    Returns a dict with: source, status ('indexed', 'updated', 'skipped')
    and chunks (number of chunks stored for this file).
    """
    pdf_path = Path(pdf_path)
    file_hash = get_file_hash(pdf_path)
    store = get_vector_store()

    existing = store.get(where={"source": pdf_path.name}, include=["metadatas"])
    existing_ids: list[str] = existing["ids"]

    # Same file already indexed -> nothing to do
    if existing_ids and existing["metadatas"][0].get("file_hash") == file_hash:
        return {
            "source": pdf_path.name,
            "status": "skipped",
            "chunks": len(existing_ids),
        }

    chunks = process_pdf(pdf_path)
    if not chunks:
        raise ValueError(f"No readable text found in {pdf_path.name}")

    for chunk in chunks:
        chunk.metadata["file_hash"] = file_hash

    # Same name but changed content -> remove old chunks first
    status = "updated" if existing_ids else "indexed"
    if existing_ids:
        store.delete(ids=existing_ids)

    store.add_documents(
        chunks, ids=[str(chunk.metadata["chunk_id"]) for chunk in chunks]
    )
    return {"source": pdf_path.name, "status": status, "chunks": len(chunks)}


def index_all_pdfs(directory: Path = config.RAW_DATA_DIR) -> list[dict[str, str | int]]:
    """Index every PDF inside a folder."""
    results: list[dict[str, str | int]] = []
    for pdf_file in sorted(Path(directory).glob("*.pdf")):
        results.append(index_pdf(pdf_file))
    return results


def list_indexed_documents() -> dict[str, int]:
    """Return {document name: number of chunks} for everything in ChromaDB."""
    data = get_vector_store().get(include=["metadatas"])
    counts = Counter(str(meta["source"]) for meta in data["metadatas"])
    return dict(sorted(counts.items()))


# ---------- Safe PDF upload ----------
class UploadError(ValueError):
    """Raised when an uploaded file is rejected."""


def validate_upload(file_name: str, content: bytes) -> str:
    """Check an uploaded file and return a safe file name.

    Rules: the name must end with .pdf, the file must not be empty,
    must be at most MAX_FILE_SIZE_MB, and must start like a real PDF.
    """
    # Keep only the file name (no folders) and replace unusual characters
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(file_name or "").name)

    if not safe_name.lower().endswith(".pdf") or len(safe_name) <= 4:
        raise UploadError("Only PDF files are allowed.")
    if not content:
        raise UploadError("The uploaded file is empty.")
    if len(content) > config.MAX_FILE_SIZE_BYTES:
        raise UploadError(
            f"The file is too large. Maximum size is {config.MAX_FILE_SIZE_MB} MB."
        )
    if b"%PDF-" not in content[:1024]:
        raise UploadError("The file does not look like a valid PDF.")

    return safe_name


def ingest_uploaded_pdf(file_name: str, content: bytes) -> dict[str, str | int]:
    """Validate an uploaded PDF, index it, and save it to data/raw/.

    The file is processed in a temporary folder first. It is copied to
    data/raw/ only if indexing succeeds, so a bad upload never replaces
    a good document.
    """
    safe_name = validate_upload(file_name, content)

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir) / safe_name
        temp_path.write_bytes(content)
        result = index_pdf(temp_path)

        config.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(temp_path, config.RAW_DATA_DIR / safe_name)

    return result


if __name__ == "__main__":
    # Usage:
    #   uv run python -m app.ingestion                      -> index all PDFs in data/raw/
    #   uv run python -m app.ingestion path/to/file.pdf     -> index one PDF
    if len(sys.argv) > 1:
        outcomes = [index_pdf(Path(sys.argv[1]))]
    else:
        outcomes = index_all_pdfs()
        if not outcomes:
            print("No PDF files found in data/raw/")

    for outcome in outcomes:
        print(f"{outcome['status']:>8} | {outcome['source']} | {outcome['chunks']} chunks")

    print("\nIndexed documents in ChromaDB:")
    for name, count in list_indexed_documents().items():
        print(f"- {name}: {count} chunks")