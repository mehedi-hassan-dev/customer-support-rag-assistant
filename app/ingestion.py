"""PDF ingestion: load PDFs, extract text per page, and clean the text."""

import re
from pathlib import Path

from langchain_core.documents import Document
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


if __name__ == "__main__":
    # Quick manual test: preview every PDF inside data/raw/
    pdf_files = sorted(config.RAW_DATA_DIR.glob("*.pdf"))
    if not pdf_files:
        print("No PDF files found in data/raw/")

    for pdf_file in pdf_files:
        pages = load_pdf(pdf_file)
        print(f"\n=== {pdf_file.name} | pages with text: {len(pages)} ===")
        for doc in pages:
            print("metadata:", doc.metadata)
            print("characters:", len(doc.page_content))
            print(doc.page_content[:300])