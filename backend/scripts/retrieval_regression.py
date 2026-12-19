"""Step 13 retrieval regression: did the latency work change any ranking?

The Step 12 raw results (`e2e_raw_v1.json`, frozen and hash-pinned) store, per
question, the 20 reranked candidate IDs the frozen pipeline produced. That
file is the "before" ranking, so no extra "before" run is needed.

This script runs the CURRENT pipeline (`pipeline.default_retrieve`, top_k=20:
the same call the Step 12 runner made) for the same 30 questions and compares.

    strict check: the top-5 (what Gemini sees) must be identical, in order
    reported:     top-20 identity and the positions that differ (deep dense
                  ranks are known to vary slightly between runs, see Step 10)

Step 15C.1 added the score differences, Hit@K / MRR, stage latencies and the number of
HTTP requests really sent, plus --output so that every run gets its own file.

USES REAL APIs: 30 embeddings + 30 Pinecone searches + 30 reranks. NO generation.
Run from backend/:

  python -m scripts.retrieval_regression --output ../data/eval/latency/<NEW>.json
"""

import argparse
import json
import logging
import platform
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pinecone

from app.core.readiness import ensure_ready
from app.evaluation.e2e_metrics import latency_stats
from app.evaluation.e2e_models import RawRecord
from app.evaluation.e2e_runner import load_run
from app.evaluation.metrics import first_relevant_rank, summarize
from app.generation import pipeline
from app.models.document import RetrievalResult
from scripts.latency_benchmark import install_timers, restore_timers

RAW = Path("../data/eval/generation/e2e_raw_v1.json")
OUTPUT = Path("../data/eval/latency/step13_retrieval_regression.json")
TOP_GENERATION = 5   # the frozen evidence depth that reaches the LLM


def compare(record: RawRecord, results: Sequence[RetrievalResult]) -> dict:
    """Compare one question's current ranking with its frozen ranking (no network)."""
    frozen = [chunk.chunk_id for chunk in record.ranked_chunks]
    current = [result.vector_id for result in results]
    # Chunk ID -> frozen score, so scores are compared per CHUNK even if a rank moved.
    frozen_scores = {chunk.chunk_id: chunk.score for chunk in record.ranked_chunks}
    score_diffs = [abs(result.score - frozen_scores[result.vector_id])
                   for result in results if result.vector_id in frozen_scores]
    # zip pairs position i of both lists; enumerate(start=1) gives 1-based ranks.
    diff = [rank for rank, (old, new) in enumerate(zip(frozen, current), start=1) if old != new]
    accepted = record.accepted_chunk_ids or []   # empty for the 5 off-corpus questions
    return {
        "id": record.id,
        "top5_same": frozen[:TOP_GENERATION] == current[:TOP_GENERATION],
        "top20_same": frozen == current,
        "diff_positions": diff,
        "max_score_diff": max(score_diffs, default=None),
        "frozen_first_relevant_rank": first_relevant_rank(frozen, accepted),
        "first_relevant_rank": first_relevant_rank(current, accepted),
        # The pipeline falls back to hybrid if reranking fails. That must not pass as "reranked".
        "reranked": all(result.retrieval_method == "reranked" for result in results),
        "ranking": [{"chunk_id": result.vector_id, "score": result.score, "hybrid_rank": result.hybrid_rank}
                    for result in results],
    }


def count_http_requests(counts: Counter) -> None:
    """Count every request at the lowest httpx level, so automatic SDK retries count too."""
    original = httpx.HTTPTransport.handle_request

    def counting(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        # The last path part names the operation: "embeddings", "search", "rerank", ...
        counts[f"{request.url.host.split('.')[-2]}:{path.rsplit('/', 1)[-1]}"] += 1
        return original(self, request)

    httpx.HTTPTransport.handle_request = counting


def metrics(cases: Sequence[dict], answerable: set[str], key: str) -> dict:
    """Hit@K and MRR@10 over the answerable questions (off-corpus ones have no right answer)."""
    return summarize([case[key] for case in cases if case["id"] in answerable]).model_dump()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=OUTPUT, help="NEW result file (never overwritten)")
    parser.add_argument("--label", default="", help="free text saved with the result, e.g. the image digest")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite {args.output}")
    # INFO lines report tokens, cost and rerank units as the providers returned them.
    logging.basicConfig(level=logging.WARNING, format="%(name)s: %(message)s")
    logging.getLogger("app").setLevel(logging.INFO)

    run = load_run(RAW)
    http_requests: Counter = Counter()
    count_http_requests(http_requests)
    ensure_ready()   # BM25 + Pinecone connection first: the timings below are then "warm"

    cases: list[dict] = []
    stages: dict[str, list[float]] = defaultdict(list)   # stage name -> one duration per question
    install_timers(stages)
    try:
        for record in run.records:
            # One call per question, no retry here: an error stops the run.
            case = compare(record, pipeline.default_retrieve(record.question, top_k=20))
            cases.append(case)
            print(f"{record.id:<10} top-5 {'same' if case['top5_same'] else 'DIFFERENT'} | "
                  f"top-20 {'same' if case['top20_same'] else 'differs at ' + str(case['diff_positions'])} | "
                  f"max score diff {case['max_score_diff']}")
    finally:
        restore_timers()
        # Also after an error: answers that were paid for are kept ("complete" is then false).
        save_report(args, run.records, cases, stages, http_requests)


def save_report(args: argparse.Namespace, records: Sequence[RawRecord], cases: list[dict],
                stages: dict[str, list[float]], http_requests: Counter) -> None:
    """Print the totals and write the result file."""
    answerable = {record.id for record in records if record.expected_answerable}
    top5 = sum(case["top5_same"] for case in cases)
    top20 = sum(case["top20_same"] for case in cases)
    report = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "label": args.label,
        "pinecone_sdk": pinecone.__version__,
        "python": platform.python_version(),
        "compared_against": RAW.as_posix(),
        "complete": len(cases) == len(records),
        "questions": len(cases),
        "top5_identical": top5,
        "top20_identical": top20,
        "all_reranked": all(case["reranked"] for case in cases),
        "max_score_diff": max((case["max_score_diff"] or 0.0 for case in cases), default=None),
        "metrics_frozen": metrics(cases, answerable, "frozen_first_relevant_rank"),
        "metrics_current": metrics(cases, answerable, "first_relevant_rank"),
        "http_requests": dict(http_requests),
        "latency_ms": {stage: latency_stats(values) for stage, values in stages.items()},
        "cases": cases,
    }
    print(f"\nTop-5 identical: {top5}/{len(cases)} | top-20 identical: {top20}/{len(cases)}")
    print(json.dumps({key: value for key, value in report.items() if key != "cases"}, indent=1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:   # "x": never overwrite
        json.dump(report, file, indent=2)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
