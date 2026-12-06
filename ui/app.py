"""Streamlit chat interface for the ShopMate Customer Support Assistant.

Run with:  uv run streamlit run ui/app.py
"""

import logging
import sys
from pathlib import Path

# Make the project root importable, so "from app import ..." works
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

from app import config  # noqa: E402
from app.ingestion import (  # noqa: E402
    get_vector_store,
    ingest_uploaded_pdf,
    list_indexed_documents,
)
from app.rag_chain import ChatMessage, RagError, answer_question  # noqa: E402

logger = logging.getLogger(__name__)

STATUS_LABELS = {
    "indexed": "Indexed",
    "updated": "Updated (file content changed)",
    "skipped": "Already indexed (skipped)",
}

st.set_page_config(page_title="ShopMate Support Assistant", page_icon="🛍️")


@st.cache_resource(show_spinner="Loading the embedding model (first time only)...")
def load_models() -> bool:
    """Load the embedding model and open the vector database once."""
    get_vector_store()
    return True


def render_sources(sources: list[dict]) -> None:
    """Show source citations below an answer."""
    if not sources:
        return
    st.markdown("**Sources:**")
    for source in sources:
        st.markdown(f"- 📄 `{source['document']}`, page {source['page']}")
    with st.expander("Show source snippets"):
        for source in sources:
            st.caption(f"{source['document']}, page {source['page']}")
            st.write(source["snippet"])


def process_uploads(files: list) -> None:
    """Validate and index every uploaded PDF, showing one message per file."""
    if not files:
        st.warning("Please choose at least one PDF file first.")
        return

    with st.spinner("Processing documents..."):
        for file in files:
            try:
                result = ingest_uploaded_pdf(file.name, file.getvalue())
            except ValueError as error:  # UploadError is also a ValueError
                st.error(f"{file.name}: {error}")
                continue
            except Exception:
                logger.exception("Could not process %s", file.name)
                st.error(f"{file.name}: could not be processed.")
                continue

            label = STATUS_LABELS.get(str(result["status"]), "Done")
            st.success(f"{file.name}: {label} ({result['chunks']} chunks)")


load_models()

if "messages" not in st.session_state:
    st.session_state.messages = []  # each item: role, content, sources

# ---------- Sidebar: documents ----------
with st.sidebar:
    st.header("📚 Documents")
    uploaded_files = st.file_uploader(
        f"Upload PDF files (max {config.MAX_FILE_SIZE_MB} MB each)",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if st.button("Process documents", type="primary"):
        process_uploads(uploaded_files)

    st.subheader("Indexed documents")
    documents = list_indexed_documents()
    if documents:
        for name, chunk_count in documents.items():
            st.caption(f"📄 {name} ({chunk_count} chunks)")
    else:
        st.caption("No documents indexed yet.")

    st.divider()
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ---------- Main area: chat ----------
st.title("🛍️ ShopMate Support Assistant")
st.caption(
    "Answers come only from ShopMate support documents. "
    "For order or account questions, please contact support."
)

if not documents:
    st.warning(
        "No documents are indexed yet. Upload PDFs in the sidebar "
        "and click **Process documents**."
    )

if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.write(
            "Hi! I'm the ShopMate support assistant. "
            "Ask me about returns, shipping, warranty, payments, or accounts."
        )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        render_sources(message["sources"])

question = st.chat_input(
    "Ask a question about ShopMate policies...",
    max_chars=config.MAX_QUESTION_LENGTH,
)

if question:
    # History for the model: only the earlier messages (it trims to the last few)
    history = [
        ChatMessage(role=item["role"], content=item["content"])
        for item in st.session_state.messages
    ]

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the support documents..."):
                result = answer_question(question, history)
        except (RuntimeError, RagError, ValueError) as error:
            st.error(f"Sorry, something went wrong. {error}")
        except Exception:
            logger.exception("Unexpected error while answering")
            st.error("Sorry, something went wrong on our side. Please try again.")
        else:
            sources = [source.model_dump() for source in result.sources]
            st.markdown(result.answer)
            render_sources(sources)

            # Save both messages only after a successful answer
            st.session_state.messages.append(
                {"role": "user", "content": question, "sources": []}
            )
            st.session_state.messages.append(
                {"role": "assistant", "content": result.answer, "sources": sources}
            )