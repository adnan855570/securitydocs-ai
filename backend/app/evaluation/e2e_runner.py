"""Run the FROZEN Step 11 pipeline over the Step 12 benchmark, with safe resume.

Per question (one embedding + one Pinecone search + one rerank + one LLM call):

    reranked.retrieve(question, top_k=20, fallback_to_hybrid=True)   = Step 11's retriever,
        asked for all 20 reranked candidates instead of 5 (same hybrid top-20, same rerank)
    -> reachability of the accepted evidence at 5 / 10 / 20 (automated)
    -> answer_question(question, retrieve_fn=<those same 20>)        = Step 11 unchanged:
        it keeps the top 5, builds the context, calls Gemini once, validates citations

Asking for 20 instead of 5 changes nothing about the top 5: the reranker always
scores all 20 hybrid candidates and Step 11 returns the first 5 of that order
(proved offline in tests/test_e2e_evaluation.py).

Checkpointing: the raw file is rewritten (atomically) after EVERY question, so a
crash after question 20 never costs questions 1-19 again. A saved question is
skipped on resume unless its ID is explicitly passed in `rerun_ids`.
"""

import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from app.embeddings.openrouter import EmbeddingError
from app.evaluation.e2e_metrics import is_semantic_abstention, reachability
from app.evaluation.e2e_models import E2EDataset, RankedChunk, RawRecord, RawRun, UnsupportedDataset
from app.evaluation.models import Category
from app.evaluation.runner import DatasetError
from app.generation import pipeline
from app.generation.context import EVIDENCE_TOP_K
from app.generation.llm import (
    GENERATION_TEMPERATURE,
    MAX_OUTPUT_TOKENS,
    REASONING_EFFORT,
    GenerationError,
    LLMProvider,
)
from app.models.document import RetrievalResult
from app.retrieval.dense import RetrievalError
from app.retrieval.reranked import DEFAULT_RERANK_CANDIDATES
from app.retrieval.reranker import RerankError
from app.vectorstore.pinecone_store import VectorStoreError

RAW_VERSION = "e2e-raw-v1"
# The hybrid candidate pool size (Step 9/10 constant, not a new setting).
CANDIDATE_DEPTH = DEFAULT_RERANK_CANDIDATES

# Failures recorded as status="error" instead of crashing the run. Never retried.
PIPELINE_ERRORS = (EmbeddingError, VectorStoreError, RetrievalError, RerankError, GenerationError, FileNotFoundError)

RetrieveFn = Callable[..., list[RetrievalResult]]
# TypeVar: lets _load_model return exactly the model class it was given.
ModelT = TypeVar("ModelT", bound=BaseModel)


@dataclass(frozen=True)
class BenchmarkItem:
    """One question to run, answerable or not, in a dataset-independent shape."""

    id: str
    question: str
    category: Category | None
    expected_answerable: bool
    accepted_chunk_ids: tuple[str, ...] = ()


# --- Datasets ------------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    """SHA-256 fingerprint of a file's exact bytes (any edit changes it)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_model(model: type[ModelT], path: Path) -> ModelT:
    try:
        return model.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        raise DatasetError(f"Invalid {model.__name__} file '{path}':\n{exc}") from exc


def load_e2e_dataset(path: Path) -> E2EDataset:
    return _load_model(E2EDataset, path)


def load_unsupported_dataset(path: Path) -> UnsupportedDataset:
    return _load_model(UnsupportedDataset, path)


def benchmark_items(dataset: E2EDataset, unsupported: UnsupportedDataset) -> list[BenchmarkItem]:
    """Answerable questions first, then unsupported ones; IDs must not clash."""
    items = [
        BenchmarkItem(case.id, case.question, case.category, True, tuple(case.accepted_chunk_ids))
        for case in dataset.cases
    ] + [BenchmarkItem(case.id, case.question, None, False) for case in unsupported.cases]
    ids = [item.id for item in items]
    if len(set(ids)) != len(ids):
        raise DatasetError("Answerable and unsupported datasets share a question ID")
    return items


# --- One question ------------------------------------------------------------------------------

def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_case(
    item: BenchmarkItem,
    process_first_query: bool,
    retrieve_fn: RetrieveFn | None = None,
    llm: LLMProvider | None = None,
) -> RawRecord:
    """Run one question end to end and return its raw record (errors are recorded, not raised)."""
    base = dict(id=item.id, question=item.question, category=item.category,
                expected_answerable=item.expected_answerable, started_utc=_now(),
                process_first_query=process_first_query, accepted_chunk_ids=list(item.accepted_chunk_ids))

    started = perf_counter()
    try:
        # Step 11's own retriever (reranked, hybrid fallback ON), asked for all 20.
        ranked = (retrieve_fn or pipeline.default_retrieve)(item.question, top_k=CANDIDATE_DEPTH)
    except PIPELINE_ERRORS as exc:
        return RawRecord(**base, status="error", error_type=type(exc).__name__, error_message=str(exc))
    retrieval_ms = round((perf_counter() - started) * 1000, 1)

    accepted = set(item.accepted_chunk_ids)
    ranked_chunks = [
        RankedChunk(rank=position, chunk_id=r.vector_id, score=r.score, hybrid_rank=r.hybrid_rank,
                    is_accepted=r.vector_id in accepted)
        for position, r in enumerate(ranked, start=1)
    ]
    reach: dict = {}
    if item.expected_answerable:
        rank, hits = reachability([r.vector_id for r in ranked], accepted)
        reach = dict(first_accepted_rank=rank, reached_top5=hits[5], reached_top10=hits[10], reached_top20=hits[20])

    def same_candidates(query: str, top_k: int) -> list[RetrievalResult]:
        """Hand answer_question the candidates we already retrieved (no second paid search)."""
        return ranked[:top_k]

    try:
        answer = pipeline.answer_question(item.question, retrieve_fn=same_candidates, llm=llm)
    except PIPELINE_ERRORS as exc:
        return RawRecord(**base, **reach, status="error", ranked_chunks=ranked_chunks, retrieval_ms=retrieval_ms,
                         error_type=type(exc).__name__, error_message=str(exc))

    return RawRecord(
        **base, **reach,
        status="ok",
        ranked_chunks=ranked_chunks,
        # The exact texts Step 11 put into the prompt (it keeps the first EVIDENCE_TOP_K).
        evidence_texts=[r.text for r in ranked[:EVIDENCE_TOP_K]],
        answer=answer,
        application_abstained=answer.abstained,
        semantic_abstention=is_semantic_abstention(answer.answer),
        retrieval_ms=retrieval_ms,
        generation_ms=answer.latency.generation_ms,
        # answer.latency.total_ms excludes our retrieval (its retrieve_fn only slices a list).
        total_ms=round(retrieval_ms + answer.latency.total_ms, 1),
    )


# --- The raw results file ------------------------------------------------------------------------

def new_run(dataset: E2EDataset, dataset_sha: str, unsupported: UnsupportedDataset, unsupported_sha: str,
            generation_model: str) -> RawRun:
    """An empty raw-results file carrying the frozen settings it was produced with."""
    return RawRun(
        version=RAW_VERSION, generation_model=generation_model, temperature=GENERATION_TEMPERATURE,
        max_output_tokens=MAX_OUTPUT_TOKENS, reasoning_effort=REASONING_EFFORT, evidence_top_k=EVIDENCE_TOP_K,
        candidate_depth=CANDIDATE_DEPTH, dataset_version=dataset.version, dataset_sha256=dataset_sha,
        unsupported_version=unsupported.version, unsupported_sha256=unsupported_sha, created_utc=_now(),
    )


def same_settings(saved: RawRun, fresh: RawRun) -> bool:
    """True if a saved run used the same datasets and generation settings (records ignored)."""
    ignored = {"records", "created_utc"}
    return saved.model_dump(exclude=ignored) == fresh.model_dump(exclude=ignored)


def load_run(path: Path) -> RawRun | None:
    """The saved raw run, or None if the file does not exist yet."""
    return _load_model(RawRun, path) if path.exists() else None


def save_run(run: RawRun, path: Path) -> None:
    """Atomic write: write a temporary file, then swap it in with one rename.

    os.replace is atomic on the same disk, so a crash mid-write leaves either the
    old complete file or the new complete file, never half a JSON document.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(run.model_dump_json(indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def describe(record: RawRecord) -> str:
    """One short progress line (no prompts, no keys)."""
    if record.status == "error":
        return f"ERROR {record.error_type}: {record.error_message} | status: saved (not retried)"
    parts = [f"retrieval: {record.retrieval_ms / 1000:.1f} s", f"generation: {record.generation_ms / 1000:.1f} s"]
    cost = record.answer.usage.cost if record.answer else None
    parts.append(f"cost: ${cost:.6f}" if cost is not None else "cost: unavailable")
    if record.expected_answerable:
        parts.append(f"evidence in top-5: {'yes' if record.reached_top5 else 'NO'}")
    parts.append(f"abstained: {record.semantic_abstention}")
    return " | ".join(parts) + " | status: saved"


def run_benchmark(
    items: list[BenchmarkItem],
    run: RawRun,
    path: Path,
    rerun_ids: frozenset[str] = frozenset(),
    retrieve_fn: RetrieveFn | None = None,
    llm: LLMProvider | None = None,
    progress: Callable[[str], None] = print,
) -> RawRun:
    """Run every item not yet in `run`, saving after each one. Returns the updated run.

    rerun_ids: the explicit force option; only these saved questions are run again
    (their old record is replaced). Never used in the official run.
    """
    known = {item.id for item in items}
    if unknown := sorted(set(rerun_ids) - known):   # := assigns and tests in one step
        raise ValueError(f"Unknown question IDs to rerun: {unknown}")

    # Dict keyed by question ID: one record per question, so a duplicate is impossible.
    records = {record.id: record for record in run.records}
    first_in_process = True
    for index, item in enumerate(items, start=1):
        label = f"[{index:02d}/{len(items)}] {item.id}"
        if item.id in records and item.id not in rerun_ids:
            progress(f"{label} already saved, skipped")
            continue
        record = run_case(item, first_in_process, retrieve_fn=retrieve_fn, llm=llm)
        first_in_process = False
        records[item.id] = record
        # model_copy(update=...) builds a NEW run object instead of mutating the old one;
        # records stay in benchmark order.
        run = run.model_copy(update={"records": [records[i.id] for i in items if i.id in records]})
        save_run(run, path)
        progress(f"{label} {describe(record)}")
    return run
