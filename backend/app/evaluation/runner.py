"""Run the benchmark: load cases, retrieve per question, score, save a report.

The runner does NOT know how retrieval works. It calls the existing
app.retrieval.dense.retrieve (or any function with the same signature), so a
future retriever can be evaluated on exactly the same benchmark.
"""

# defaultdict: a dict that creates a default value for missing keys.
from collections import defaultdict
# Callable = type hint for "a function we can call".
from collections.abc import Callable
# timezone.utc: store timestamps unambiguously (no local-time confusion).
from datetime import datetime, timezone
# partial(f, x=1) = a new function that calls f with x=1 already filled in.
from functools import partial
from pathlib import Path

# ValidationError: raised by Pydantic when data doesn't match a model.
from pydantic import ValidationError

from app.core.config import settings
from app.evaluation.metrics import RECALL_KS, first_relevant_rank, is_hit_at_k, reciprocal_rank, summarize
from app.evaluation.models import (
    EvaluationCase,
    EvaluationDataset,
    EvaluationReport,
    QuestionResult,
    RetrievedItem,
)
from app.models.document import RetrievalResult
# The EXISTING baseline retriever; evaluation must not reimplement retrieval.
from app.retrieval.dense import retrieve

# Results fetched per question; also the MRR depth (MRR@10).
DEFAULT_TOP_K = 10

# Characters of chunk text kept per result in the report (enough to recognise it).
TEXT_PREVIEW_CHARS = 160

# Shape of a retriever: (question, top_k=...) -> ranked RetrievalResults.
RetrieveFn = Callable[..., list[RetrievalResult]]


class DatasetError(Exception):
    """The benchmark file is missing, not JSON, or fails validation."""


def load_dataset(path: Path) -> EvaluationDataset:
    """Read and validate a benchmark JSON file."""
    try:
        # read_text() opens, reads and closes the file in one call.
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:  # missing file, permission denied, ...
        raise DatasetError(f"Cannot read dataset '{path}': {exc}") from exc

    try:
        # Parses the JSON text AND validates every field/case in one step.
        return EvaluationDataset.model_validate_json(raw)
    except ValidationError as exc:  # also covers invalid JSON syntax
        raise DatasetError(f"Invalid dataset '{path}':\n{exc}") from exc


def check_same_questions(original: EvaluationDataset, remapped: EvaluationDataset) -> None:
    """Raise DatasetError unless both versions ask the SAME questions.

    Only relevant_vector_ids may differ between benchmark versions (chunk
    boundaries change); IDs, question texts and categories must be identical,
    otherwise their scores are not comparable.
    """
    # Tuples compare field by field, in dataset order.
    def signature(dataset: EvaluationDataset) -> list[tuple[str, str, str]]:
        return [(case.id, case.question, case.category) for case in dataset.cases]

    if signature(original) != signature(remapped):
        raise DatasetError(f"'{remapped.version}' does not ask the same questions as '{original.version}'")


def find_unknown_ids(dataset: EvaluationDataset, known_ids: set[str]) -> list[str]:
    """Ground-truth IDs that don't exist in a corpus (empty list = all valid)."""
    # Set difference keeps IDs absent from the corpus; sorted for stable output.
    return sorted({vid for case in dataset.cases for vid in case.relevant_vector_ids} - known_ids)


def evaluate_case(case: EvaluationCase, retrieve_fn: RetrieveFn, top_k: int) -> QuestionResult:
    """Retrieve top_k chunks for one question and score them against its ground truth."""
    results = retrieve_fn(case.question, top_k=top_k)
    retrieved_ids = [result.vector_id for result in results]

    rank = first_relevant_rank(retrieved_ids, case.relevant_vector_ids, depth=top_k)

    return QuestionResult(
        id=case.id,
        question=case.question,
        category=case.category,
        relevant_vector_ids=case.relevant_vector_ids,
        needs_review=case.needs_review,
        first_relevant_rank=rank,
        reciprocal_rank=reciprocal_rank(rank),
        hit_at_k={k: is_hit_at_k(rank, k) for k in RECALL_KS},
        retrieved=[
            RetrievedItem(
                rank=position,
                vector_id=result.vector_id,
                score=result.score,
                is_relevant=result.vector_id in case.relevant_vector_ids,
                text_preview=result.text[:TEXT_PREVIEW_CHARS],
                # Step 9 diagnostics: set by lexical/hybrid results, None for dense.
                dense_rank=result.dense_rank,
                lexical_rank=result.lexical_rank,
                # Step 10: set by reranked results, None otherwise.
                hybrid_rank=result.hybrid_rank,
            )
            # start=1 so the first result gets rank 1, matching the metrics.
            for position, result in enumerate(results, start=1)
        ],
    )


def run_evaluation(
    dataset: EvaluationDataset,
    retrieve_fn: RetrieveFn | None = None,
    top_k: int = DEFAULT_TOP_K,
    retriever_name: str | None = None,
    namespace: str | None = None,
) -> EvaluationReport:
    """Evaluate every case and aggregate overall and per-category metrics.

    retrieve_fn: Retriever to evaluate; None = the existing dense retriever.
        Tests pass a fake so no paid API is ever called.
    top_k: Results per question; must cover the largest reported K.
    retriever_name: Label stored in the report (defaults to the dense baseline).
    namespace: Pinecone namespace to search; None = the configured default.
    """
    # Recall@10 is meaningless if we only fetched 5 results.
    if top_k < max(RECALL_KS):
        raise ValueError(f"top_k must be at least {max(RECALL_KS)} to report Recall@{max(RECALL_KS)}")

    namespace = namespace or settings.pinecone_namespace
    # Baseline IDs scored against cleaned chunks (or vice versa) would give
    # plausible-looking but meaningless numbers, so refuse before any API call.
    if dataset.namespace is not None and dataset.namespace != namespace:
        raise ValueError(f"Dataset '{dataset.version}' is for namespace '{dataset.namespace}', not '{namespace}'")

    # partial() pre-fills namespace=..., so the result is called like any retriever.
    # Resolved at call time (not as a default argument) so tests can patch `retrieve`.
    search = retrieve_fn or partial(retrieve, namespace=namespace)

    # One retrieval per case, in dataset order.
    questions = [evaluate_case(case, search, top_k) for case in dataset.cases]

    # defaultdict(list) creates an empty list the first time a category is seen.
    ranks_by_category: defaultdict[str, list[int | None]] = defaultdict(list)
    for question in questions:
        ranks_by_category[question.category].append(question.first_relevant_rank)

    return EvaluationReport(
        timestamp=datetime.now(timezone.utc),
        retriever=retriever_name or f"dense / pinecone / {namespace}",
        embedding_model=settings.embedding_model,
        pinecone_index=settings.pinecone_index,
        pinecone_namespace=namespace,
        top_k=top_k,
        dataset_version=dataset.version,
        question_count=len(questions),
        overall=summarize([question.first_relevant_rank for question in questions]),
        # sorted() keeps category order stable between runs (easy diffing).
        per_category={name: summarize(ranks) for name, ranks in sorted(ranks_by_category.items())},
        questions=questions,
    )


def save_report(report: EvaluationReport, path: Path) -> None:
    """Write the report as JSON, refusing to overwrite an existing file.

    Historical results are the whole point of a benchmark, so an existing
    file raises FileExistsError instead of being silently replaced.
    """
    # parents=True creates missing folders; exist_ok=True: fine if they exist.
    path.parent.mkdir(parents=True, exist_ok=True)
    # Mode "x" = create a NEW file; Python raises FileExistsError if it exists.
    with path.open("x", encoding="utf-8") as file:
        # model_dump_json turns the whole report (dates included) into JSON text.
        file.write(report.model_dump_json(indent=2))
