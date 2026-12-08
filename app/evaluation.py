"""Evaluation helpers: load test cases and check retrieval quality.

The RAGAS evaluation will be added to this file in the next step.
"""

import json
from pathlib import Path

from pydantic import BaseModel, ValidationError

from app import config
from app.retriever import retrieve


class EvalCase(BaseModel):
    """One evaluation question with its expected answer and source."""

    question: str
    ground_truth: str
    expected_source: str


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


if __name__ == "__main__":
    # Usage: uv run python -m app.evaluation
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
    output_file = config.RESULTS_DIR / "retrieval_check.json"
    output_file.write_text(
        json.dumps({"summary": summary, "rows": retrieval_rows}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved details to {output_file}")