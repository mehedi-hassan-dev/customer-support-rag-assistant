"""PDF ingestion: load PDFs, clean text, and split into chunks."""

import re
from pathlib import Path

from langchain_core.documents import Document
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


if __name__ == "__main__":
    # Quick manual test: preview chunks of every PDF inside data/raw/
    pdf_files = sorted(config.RAW_DATA_DIR.glob("*.pdf"))
    if not pdf_files:
        print("No PDF files found in data/raw/")

    total_chunks = 0
    for pdf_file in pdf_files:
        chunks = process_pdf(pdf_file)
        total_chunks += len(chunks)
        print(f"\n=== {pdf_file.name} | chunks: {len(chunks)} ===")
        for chunk in chunks:
            print(
                f"- {chunk.metadata['chunk_id']} "
                f"| {len(chunk.page_content)} chars"
            )

    print(f"\nTotal chunks from {len(pdf_files)} PDFs: {total_chunks}")

    # Show one full chunk so you can read it
    if pdf_files:
        first_chunks = process_pdf(pdf_files[0])
        if first_chunks:
            print("\n--- Sample chunk ---")
            print("metadata:", first_chunks[0].metadata)
            print(first_chunks[0].page_content)