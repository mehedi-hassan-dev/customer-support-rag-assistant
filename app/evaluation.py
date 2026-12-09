"""Evaluation: test cases, retrieval check, and RAGAS scoring.

Usage:
  uv run python -m app.evaluation retrieval
  uv run python -m app.evaluation ragas --limit 3
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

from pydantic import BaseModel, ValidationError

from app import config
from app.rag_chain import RagError, generate_answer
from app.retriever import retrieve

RAG_OUTPUTS_FILE = config.RESULTS_DIR / "rag_outputs.jsonl"
RAGAS_SCORES_FILE = config.RESULTS_DIR / "ragas_scores.jsonl"
RAGAS_SUMMARY_FILE = config.RESULTS_DIR / "ragas_summary.json"
RETRIEVAL_CHECK_FILE = config.RESULTS_DIR / "retrieval_check.json"

# Groq accepts only 1 answer per request (n=1), so this must stay 1
ANSWER_RELEVANCY_STRICTNESS = 1


class EvaluationStopped(RuntimeError):
    """Raised when the evaluation must stop (progress is already saved)."""


class EvalCase(BaseModel):
    """One evaluation question with its expected answer and source."""

    question: str
    ground_truth: str
    expected_source: str


# ---------- Small file helpers ----------
def read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file. A missing file gives an empty list."""
    path = Path(path)
    if not path.exists():
        return []
    rows: list[dict] = []
    with open(path, encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, rows: list[dict]) -> None:
    """Add rows to the end of a JSONL file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def average_scores(rows: list[dict]) -> dict[str, float | None]:
    """Average every metric over all rows, ignoring missing (None) values."""
    names: list[str] = []
    for row in rows:
        for name in row["scores"]:
            if name not in names:
                names.append(name)

    averages: dict[str, float | None] = {}
    for name in names:
        values = [row["scores"][name] for row in rows if row["scores"].get(name) is not None]
        averages[name] = round(sum(values) / len(values), 3) if values else None
    return averages


# ---------- Test cases and retrieval check ----------
def load_test_cases(path: Path = config.TEST_CASES_FILE) -> list[EvalCase]:
    """Read test cases from a JSONL file (one JSON object per line)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Test cases file not found: {path}")

    cases: list[EvalCase] = []
    with open(path, encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                cases.append(EvalCase.model_validate(json.loads(line)))
            except (json.JSONDecodeError, ValidationError) as exc:
                raise ValueError(
                    f"Invalid test case on line {line_number} of {path.name}"
                ) from exc
    return cases



def select_cases(cases: list[EvalCase], limit: int | None) -> list[EvalCase]:
    """Pick `limit` questions spread evenly across all documents.

    Takes one question from each document in turn, so a small test still
    covers every document. The original file order is kept.
    """
    if not limit or limit >= len(cases):
        return cases

    groups: dict[str, list[EvalCase]] = {}
    for case in cases:
        groups.setdefault(case.expected_source, []).append(case)

    chosen: list[EvalCase] = []
    position = 0
    while len(chosen) < limit:
        added = False
        for group in groups.values():
            if position < len(group) and len(chosen) < limit:
                chosen.append(group[position])
                added = True
        if not added:
            break
        position += 1

    chosen_questions = {case.question for case in chosen}
    return [case for case in cases if case.question in chosen_questions]

    cases: list[EvalCase] = []
    with open(path, encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                cases.append(EvalCase.model_validate(json.loads(line)))
            except (json.JSONDecodeError, ValidationError) as exc:
                raise ValueError(
                    f"Invalid test case on line {line_number} of {path.name}"
                ) from exc
    return cases


def check_retrieval(cases: list[EvalCase]) -> list[dict]:
    """Check whether the expected document appears in the retrieved chunks.

    This makes no Groq calls, so it is free and fast.
    """
    rows: list[dict] = []
    for case in cases:
        result = retrieve(case.question)
        sources = [chunk.source for chunk in result.chunks]
        rank = (
            sources.index(case.expected_source) + 1
            if case.expected_source in sources
            else None
        )
        rows.append(
            {
                "question": case.question,
                "expected_source": case.expected_source,
                "rank": rank,
                "best_score": round(result.best_score, 3),
                "retrieved_sources": sources,
            }
        )
    return rows


def summarize_retrieval(rows: list[dict]) -> dict:
    """Return hit rate (expected document found in top K) and average rank."""
    total = len(rows)
    ranks = [row["rank"] for row in rows if row["rank"] is not None]
    return {
        "total_questions": total,
        "hits": len(ranks),
        "hit_rate": round(len(ranks) / total, 3) if total else 0.0,
        "average_rank_of_hits": round(sum(ranks) / len(ranks), 2) if ranks else None,
        "top_k": config.TOP_K,
        "similarity_threshold": config.SIMILARITY_THRESHOLD,
    }


# ---------- Step 1: run our RAG system on every test question ----------
def generate_rag_outputs(
    cases: list[EvalCase],
    cache_path: Path = RAG_OUTPUTS_FILE,
    pause_seconds: float = 2.0,
) -> list[dict]:
    """Get our system's answer and retrieved chunks for every test case.

    Each result is saved right away, so a stopped run can continue later.
    """
    cached = {row["question"]: row for row in read_jsonl(cache_path)}
    records: list[dict] = []

    for index, case in enumerate(cases, start=1):
        if case.question in cached:
            records.append(cached[case.question])
            continue

        print(f"[{index}/{len(cases)}] Generating answer: {case.question}")
        retrieval = retrieve(case.question)
        try:
            chat_answer = generate_answer(case.question, retrieval)
        except RagError as error:
            raise EvaluationStopped(
                f"Stopped at question {index}: {error} Progress is saved. "
                "Wait a minute, then run the same command again."
            ) from None

        row = {
            "question": case.question,
            "ground_truth": case.ground_truth,
            "expected_source": case.expected_source,
            "answer": chat_answer.answer,
            "contexts": [chunk.text for chunk in retrieval.chunks],
            "retrieved_sources": [chunk.source for chunk in retrieval.chunks],
            "cited_sources": [source.document for source in chat_answer.sources],
        }
        append_jsonl(cache_path, [row])
        cached[case.question] = row
        records.append(row)

        if pause_seconds > 0:
            time.sleep(pause_seconds)

    return records


# ---------- Step 2: score with RAGAS ----------
def build_ragas_components() -> tuple:
    """Create the judge LLM, embeddings and the four metrics for RAGAS."""
    try:
        from langchain_groq import ChatGroq
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import (
            Faithfulness,
            LLMContextPrecisionWithReference,
            LLMContextRecall,
            ResponseRelevancy,
        )
    except ImportError as exc:
        raise EvaluationStopped(
            f"Could not import RAGAS parts ({exc}). "
            "Your RAGAS version may use different names. Send me this error."
        ) from None

    from app.ingestion import get_embeddings

    judge = ChatGroq(
        model=config.EVAL_JUDGE_MODEL,
        api_key=config.get_groq_api_key(),
        temperature=0.0,
        max_tokens=config.EVAL_JUDGE_MAX_TOKENS,
        timeout=config.GROQ_TIMEOUT_SECONDS * 2,
        max_retries=2,
    )
    llm = LangchainLLMWrapper(judge)  # deprecated in RAGAS 0.4 but still works
    embeddings = LangchainEmbeddingsWrapper(get_embeddings())

    metrics = [
        ("faithfulness", Faithfulness()),
        (
            "answer_relevancy",
            ResponseRelevancy(strictness=ANSWER_RELEVANCY_STRICTNESS),
        ),
        ("context_precision", LLMContextPrecisionWithReference()),
        ("context_recall", LLMContextRecall()),
    ]
    return llm, embeddings, metrics


def score_batch(batch: list[dict], components: tuple) -> list[dict]:
    """Score one small batch of records with RAGAS."""
    from ragas import evaluate
    from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
    from ragas.run_config import RunConfig

    llm, embeddings, metrics = components

    samples = [
        SingleTurnSample(
            user_input=record["question"],
            response=record["answer"],
            retrieved_contexts=record["contexts"],
            reference=record["ground_truth"],
        )
        for record in batch
    ]

    result = evaluate(
        dataset=EvaluationDataset(samples=samples),
        metrics=[metric for _, metric in metrics],
        llm=llm,
        embeddings=embeddings,
        # One request at a time keeps us inside Groq's rate limits
        run_config=RunConfig(timeout=180, max_retries=8, max_wait=60, max_workers=1),
        raise_exceptions=False,
        show_progress=True,
    )
    frame = result.to_pandas()

    rows: list[dict] = []
    for position, record in enumerate(batch):
        scores: dict[str, float | None] = {}
        for public_name, metric in metrics:
            if metric.name not in frame.columns:
                raise ValueError(
                    f"Column '{metric.name}' not found in RAGAS result. "
                    f"Columns are: {list(frame.columns)}"
                )
            value = frame.iloc[position][metric.name]
            number = float(value) if value is not None else math.nan
            scores[public_name] = None if math.isnan(number) else round(number, 4)

        rows.append(
            {
                "question": record["question"],
                "ground_truth": record["ground_truth"],
                "expected_source": record["expected_source"],
                "answer": record["answer"],
                "scores": scores,
            }
        )
    return rows


def score_with_ragas(
    records: list[dict],
    batch_size: int = 3,
    pause_seconds: float = 10.0,
    scores_path: Path = RAGAS_SCORES_FILE,
) -> list[dict]:
    """Score all records with RAGAS in small batches (resumable).

    Only rows where all four metrics have a number are saved. Incomplete rows
    are tried again the next time you run the command.
    """
    done = {row["question"]: row for row in read_jsonl(scores_path)}
    todo = [r for r in records if r["question"] not in done and r["contexts"]]
    without_context = [r for r in records if not r["contexts"]]

    if without_context:
        print(f"Skipping {len(without_context)} question(s) with no retrieved context.")

    if todo:
        components = build_ragas_components()
        incomplete = 0
        for start in range(0, len(todo), batch_size):
            batch = todo[start : start + batch_size]
            print(f"\nScoring questions {start + 1}-{start + len(batch)} of {len(todo)} ...")
            try:
                rows = score_batch(batch, components)
            except Exception as exc:
                raise EvaluationStopped(
                    f"RAGAS stopped ({type(exc).__name__}: {str(exc)[:200]}). "
                    "Progress is saved. Run the same command again to continue."
                ) from None

            # If a metric failed for EVERY question, the metric itself has a
            # problem (not one question), so stop instead of wasting time.
            if len(rows) >= 2:
                broken = [
                    name
                    for name in rows[0]["scores"]
                    if all(row["scores"][name] is None for row in rows)
                ]
                if broken:
                    raise EvaluationStopped(
                        f"The metric(s) {broken} failed for every question in this "
                        "batch. See the 'Exception raised' lines above. "
                        "Nothing from this batch was saved."
                    )

            complete = [r for r in rows if all(v is not None for v in r["scores"].values())]
            incomplete += len(rows) - len(complete)
            append_jsonl(scores_path, complete)
            for row in complete:
                done[row["question"]] = row

            if start + batch_size < len(todo) and pause_seconds > 0:
                time.sleep(pause_seconds)

        if incomplete:
            print(f"\n{incomplete} question(s) had a missing score and were not saved. "
                  "Run the command again to retry them.")

    return [done[r["question"]] for r in records if r["question"] in done]


# ---------- Command line ----------
def run_retrieval_check() -> None:
    test_cases = load_test_cases()
    print(f"Loaded {len(test_cases)} test cases.\n")

    retrieval_rows = check_retrieval(test_cases)
    summary = summarize_retrieval(retrieval_rows)

    misses = [row for row in retrieval_rows if row["rank"] is None]
    if misses:
        print("Questions where the expected document was NOT retrieved:")
        for row in misses:
            print(f"- {row['question']}")
            print(f"    expected : {row['expected_source']}")
            print(f"    got      : {row['retrieved_sources']}")
            print(f"    best sim : {row['best_score']}")
        print()

    print("Retrieval summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RETRIEVAL_CHECK_FILE.write_text(
        json.dumps({"summary": summary, "rows": retrieval_rows}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved details to {RETRIEVAL_CHECK_FILE}")


def run_ragas(limit: int | None, batch_size: int, pause: float, fresh: bool) -> None:
    cases = load_test_cases()
    cases = select_cases(cases, limit)

    if fresh:
        for file in (RAG_OUTPUTS_FILE, RAGAS_SCORES_FILE):
            file.unlink(missing_ok=True)

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Evaluating {len(cases)} questions | judge model: {config.EVAL_JUDGE_MODEL}\n")

    records = generate_rag_outputs(cases)
    rows = score_with_ragas(records, batch_size=batch_size, pause_seconds=pause)

    summary = {
        "questions_total": len(cases),
        "questions_scored": len(rows),
        "averages": average_scores(rows),
        "settings": {
            "chat_model": config.GROQ_MODEL,
            "judge_model": config.EVAL_JUDGE_MODEL,
            "embedding_model": config.EMBEDDING_MODEL,
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP,
            "top_k": config.TOP_K,
            "similarity_threshold": config.SIMILARITY_THRESHOLD,
        },
    }
    RAGAS_SUMMARY_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nScored {len(rows)} of {len(cases)} questions.")
    print("Average scores (0.0 = worst, 1.0 = best):")
    for name, value in summary["averages"].items():
        print(f"  {name}: {value}")
    print(f"\nSaved: {RAGAS_SCORES_FILE.name}, {RAGAS_SUMMARY_FILE.name} in {config.RESULTS_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the ShopMate RAG system.")
    parser.add_argument(
        "command", nargs="?", default="retrieval", choices=["retrieval", "ragas"]
    )
    parser.add_argument("--limit", type=int, help="Use only N questions, spread across all documents.")
    parser.add_argument("--batch-size", type=int, default=3, help="Questions per RAGAS batch.")
    parser.add_argument("--pause", type=float, default=10.0, help="Seconds to wait between batches.")
    parser.add_argument("--fresh", action="store_true", help="Delete saved progress and start over.")
    args = parser.parse_args()

    try:
        if args.command == "retrieval":
            run_retrieval_check()
        else:
            run_ragas(args.limit, args.batch_size, args.pause, args.fresh)
    except (EvaluationStopped, RuntimeError, FileNotFoundError, ValueError) as error:
        print(f"\nERROR: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()