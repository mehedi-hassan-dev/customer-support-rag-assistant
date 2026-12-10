# ShopMate Customer Support Knowledge Assistant

A beginner-friendly **Retrieval-Augmented Generation (RAG)** project. It answers customer-support questions for a fictional e-commerce company, **ShopMate**, using only its internal policy and product PDFs. Every answer shows its source document and page number. When the answer is not in the documents, the assistant says so instead of guessing.

> ShopMate is a fictional company. All PDFs in `data/raw/` are synthetic and were written for this learning project.

## Problem statement

Support teams answer the same questions every day: return windows, refund times, delivery charges, warranty rules. A plain chatbot can sound confident while inventing a policy, a fee, or a deadline. That is dangerous in customer support.

This project solves the problem with RAG. The assistant first **searches approved documents**, then writes an answer **only from what it found**. It cites its sources, refuses when the documents do not contain the answer, and never answers questions about a specific customer's order or account.

## Features

- Load PDFs, extract text and page numbers, clean and split text into chunks (500 characters, 80 overlap)
- Metadata on every chunk: source file, page number, document type, chunk ID
- Local embeddings with Hugging Face Sentence Transformers (CPU only, runs on an 8 GB laptop)
- ChromaDB vector store with **duplicate protection** (SHA-256 file hash)
- Top 4 retrieval with a similarity threshold
- Answers from Groq through LangChain, with a strict prompt and structured output
- Source citations (document name and page number) built from chunk metadata, not from model text
- Refusal when the information is not in the documents
- Refusal for order-specific and account-specific questions
- Short conversation memory (last 4 messages) with follow-up question rewriting
- Streamlit chat interface with PDF upload, source display and a clear-chat button
- FastAPI backend with validated requests, safe errors and local feedback storage
- RAGAS evaluation (faithfulness, answer relevancy, context precision, context recall) with a generated report
- Unit tests that run without any API key

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (once per document)"]
        A["PDF files"] --> B["pypdf: extract text and pages"]
        B --> C["Clean text and split into chunks"]
        C --> D["Sentence Transformers embeddings (local CPU)"]
        D --> E[("ChromaDB")]
    end

    subgraph QA["Question answering"]
        Q["User question"] --> R["Rewrite follow-up using last 4 messages"]
        R --> S["Embed question and search top 4 chunks"]
        S --> T{"Similarity above threshold?"}
        T -- "No" --> U["Fixed message: could not find"]
        T -- "Yes" --> V["Strict prompt and Groq LLM"]
        V --> W["Answer with document and page sources"]
    end

    E --> S
    UI["Streamlit UI"] --> Q
    API["FastAPI"] --> Q
    UI -. "upload PDF" .-> A
    API -. "upload PDF" .-> A
```

**How a question is answered**

1. A follow-up such as "What about after 10 days?" is rewritten into a standalone question using the last 4 messages.
2. The question is embedded locally and the 4 most similar chunks are retrieved from ChromaDB.
3. If no chunk passes the similarity threshold, a fixed "not found" message is returned and the LLM is never called.
4. Otherwise a strict prompt sends the chunks to Groq. The model must answer only from the context, or report `not_found` or `account_specific`.
5. Sources are built in code from the metadata of the chunks the model used, so the model cannot invent a file name or page number.

## Tech stack

| Area | Tool |
| --- | --- |
| Language and tooling | Python 3.12, uv, pytest |
| RAG framework | LangChain |
| Embeddings | Hugging Face Sentence Transformers (`all-MiniLM-L6-v2`, local, CPU) |
| Vector database | ChromaDB (stored on disk) |
| Chat model | Groq (through `langchain-groq`) |
| PDF reading | pypdf |
| Backend | FastAPI, Pydantic, uvicorn |
| User interface | Streamlit |
| Evaluation | RAGAS |
| Configuration | python-dotenv |

## Project structure

```text
customer-support-assistant/
├── app/
│   ├── main.py          # terminal chat
│   ├── config.py        # all settings in one place
│   ├── ingestion.py     # PDF loading, chunking, embeddings, ChromaDB, safe upload
│   ├── retriever.py     # top-k search with similarity threshold
│   ├── rag_chain.py     # follow-up rewriting, Groq call, sources
│   ├── prompts.py       # strict RAG prompt and rewrite prompt
│   ├── evaluation.py    # test cases, retrieval check, RAGAS, report
│   └── api.py           # FastAPI backend
├── ui/
│   └── app.py           # Streamlit interface
├── data/
│   ├── raw/             # source PDFs
│   └── chroma_db/       # vector database (created locally, not committed)
├── evaluation/
│   ├── test_cases.jsonl # 30 questions with ground truth
│   └── results/         # evaluation outputs (only the report is committed)
├── tests/
├── .env.example
├── pyproject.toml
└── uv.lock
```

## Setup

You need Ubuntu (or another Linux or macOS system), about 2 GB of free disk space, and a free [Groq API key](https://console.groq.com).

```bash
# 1. Install uv (https://docs.astral.sh/uv/)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Get the code
git clone https://github.com/mehedi-hassan-dev/customer-support-rag-assistant
cd customer-support-assistant

# 3. Create the environment and install dependencies
#    (uv installs Python 3.12 if needed and uses CPU-only PyTorch)
uv sync

# 4. Create your settings file, then add your Groq API key
cp .env.example .env
```

Open `.env` and set `GROQ_API_KEY`. Never commit this file. It is already in `.gitignore`.

Index the sample documents (the first run also downloads the embedding model, about 90 MB):

```bash
uv run python -m app.ingestion
```

Expected output: one line per PDF with `indexed`, `updated` or `skipped`. Running the command again shows `skipped` for every file, because duplicates are never indexed twice.

## Environment variables

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `GROQ_API_KEY` | Yes | none | Your Groq API key |
| `GROQ_MODEL` | No | `llama-3.1-8b-instant` | Groq chat model. Tested with `openai/gpt-oss-120b` |
| `EMBEDDING_MODEL` | No | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model |
| `TOP_K` | No | `4` | Chunks retrieved per question |
| `SIMILARITY_THRESHOLD` | No | `0.30` | Minimum similarity for a chunk to count |
| `EVAL_JUDGE_MODEL` | No | same as `GROQ_MODEL` | Judge model for RAGAS |
| `ANONYMIZED_TELEMETRY` | No | not set | Set to `False` to hide ChromaDB telemetry messages |

Groq's available models change over time. Check the Groq console for current names.

## Run the apps

**Streamlit chat interface**

```bash
uv run streamlit run ui/app.py
```

Open `http://localhost:8501`. Use the sidebar to upload PDFs and click **Process documents**, then ask questions in the chat. Sources appear below every answer.

**FastAPI backend**

```bash
uv run uvicorn app.api:app --port 8000
```

Interactive API docs: `http://localhost:8000/docs`

**Terminal chat**

```bash
uv run python -m app.main
```

Type `clear` to reset the conversation memory and `exit` to quit.

> Avoid indexing documents from the UI and the API at the same moment. Both write to the same local ChromaDB folder.

## API examples

**Health check**

```bash
curl http://localhost:8000/health
```

```json
{"status": "ok", "version": "0.1.0", "model": "openai/gpt-oss-120b", "groq_api_key_configured": true}
```

**Ask a question**

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "Can I return a damaged item?"}'
```

```json
{
  "answer": "Yes. Damaged, defective, or incorrect items can be returned or replaced free of charge within 7 days of delivery, provided you upload photos of the item, packaging, and shipping label.",
  "sources": [
    {
      "document": "return_and_refund_policy.pdf",
      "page": 1,
      "snippet": "ShopMate Return and Refund Policy Return Window - Customers may request a return within 7 calendar days of delivery..."
    }
  ]
}
```

**Follow-up question.** The API keeps no state, so the client sends earlier messages in `history`:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What about after 10 days?", "history": [{"role": "user", "content": "Can I return a damaged item?"}, {"role": "assistant", "content": "Yes, within 7 days."}]}'
```

**Upload a PDF** (PDF only, maximum 10 MB)

```bash
curl -X POST http://localhost:8000/documents/upload -F "file=@data/raw/warranty_policy.pdf"
```

```json
{"document": "warranty_policy.pdf", "status": "skipped", "chunks": 4, "message": "This document was already indexed. Nothing changed."}
```

**List indexed documents**

```bash
curl http://localhost:8000/documents
```

The response contains `documents` (name and chunk count), `total_documents` and `total_chunks`.

**Send feedback** (saved locally to `data/feedback.jsonl`)

```bash
curl -X POST http://localhost:8000/feedback \
  -H "Content-Type: application/json" \
  -d '{"rating": "thumbs_up", "question": "Can I return a damaged item?", "answer": "Yes, within 7 days."}'
```

**Error codes**

| Code | Meaning |
| --- | --- |
| 400 | Not a PDF, fake PDF, or the PDF has no readable text |
| 413 | File is larger than 10 MB |
| 422 | Invalid request body (empty question, wrong rating, missing file) |
| 502 | The Groq service failed or is rate-limited |
| 503 | `GROQ_API_KEY` is missing on the server |
| 500 | Unexpected server error (details are only written to the server log) |

## Evaluation (RAGAS)

The project includes 30 test questions in `evaluation/test_cases.jsonl`. Each has a `ground_truth` answer and an `expected_source` document. They cover all 7 documents.

```bash
uv run python -m app.evaluation retrieval        # free check: is the right document retrieved?
uv run python -m app.evaluation ragas --limit 15 # RAGAS on 15 questions, spread across documents
uv run python -m app.evaluation ragas            # RAGAS on all questions (resumable)
uv run python -m app.evaluation report           # write evaluation/results/evaluation_report.md
```

RAGAS uses Groq as the judge and the local embedding model, so no OpenAI key is needed. Results are saved after every batch, so a run that hits a rate limit can continue where it stopped.

**Results (30 questions, December 2026)**

| Metric | Score | What it checks |
| --- | --- | --- |
| Faithfulness | 0.90 | Is every claim in the answer supported by the retrieved text? |
| Answer relevancy | 0.87 | Does the answer address the question that was asked? |
| Context precision | 0.93 | Are the useful chunks ranked near the top? |
| Context recall | 0.87 | Did retrieval find all the information needed for the correct answer? |

In the retrieval check, the expected document was in the top 4 results for **30 of 30** questions (average position 1.27).

Context precision and recall judge the **search** part. Faithfulness and answer relevancy judge the **answer-writing** part. The full report, including the weakest questions and ideas for improvement, is in [`evaluation/results/evaluation_report.md`](evaluation/results/evaluation_report.md).

**Please read these scores carefully**

- RAGAS uses a language model as the judge, so scores change a little between runs. Differences of about 0.05 or less are not meaningful.
- The same Groq model wrote the answers and judged them. This can make scores slightly optimistic.
- The weakest area is questions that need facts from several places. For example, "Which products come with a 12-month warranty?" scored 0.00 context recall. List-style questions are harder for a top-4 vector search.
- Answer relevancy was measured with one generated question per answer, because the free Groq API accepts only one completion per request.

## Testing

```bash
uv run pytest
```

The tests use fake models and a temporary folder. They do not call Groq and do not need an API key.

## Security basics

- API keys live in `.env`, which is ignored by Git. Keys are never hard-coded, logged or returned by the API (`/health` only reports whether a key exists).
- Uploads must be real PDFs: the extension, the `%PDF-` file header, a non-empty body and the 10 MB limit are all checked, and file names are sanitised against path traversal.
- Uploaded files are processed in a temporary folder first, so a bad upload cannot replace a good document.
- Questions about a specific order or account are refused in two ways: a code check for clear patterns (such as order IDs) and a prompt rule for the rest.
- Error responses are generic. Details stay in the server log.

## Limitations

- The API has **no authentication or rate limiting**. Do not expose it to the public internet as it is.
- Only text-based PDFs work. Scanned PDFs, images and complex tables are not read (no OCR).
- Search uses vector similarity only, without keyword search or reranking.
- Questions that combine facts from many chunks can be incomplete.
- Everything runs on one local ChromaDB folder, with no multi-user support.
- The API checks the 10 MB limit after the server receives the file. A production setup should also limit request size in a reverse proxy.
- English documents and questions only.
- The test set is small (30 questions), synthetic, and covers questions that have an answer. Refusals and order-specific questions were tested by hand and in unit tests, not with RAGAS.
- The free Groq tier has rate and token limits, so full evaluation runs can take a long time.
- Feedback is only stored locally. It is not used to improve the system.

## Future improvements

- Hybrid search (keyword and vector) and a reranking step
- A larger test set that includes questions with no answer and order-specific questions
- Authentication, rate limiting and request size limits for the API
- OCR support for scanned PDFs
- Streaming answers in the Streamlit interface
- A small page to review stored feedback
- GitHub Actions to run the tests on every push
- Support for Bangla documents and questions

## Author

Built as a learning and portfolio project by GitHub user [@mehedi-hassan-dev](https://github.com/mehedi-hassan-dev).