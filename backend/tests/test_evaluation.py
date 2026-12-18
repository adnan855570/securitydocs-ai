"""Tests for app.evaluation (dataset models, metrics, runner).

NO test contacts OpenRouter or Pinecone: the runner is given a fake retriever
that returns prepared RetrievalResults in a chosen order.
"""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

# Import the module itself so monkeypatch can replace names inside it.
from app.evaluation import runner
from app.evaluation.metrics import first_relevant_rank, is_hit_at_k, reciprocal_rank, summarize
from app.evaluation.models import EvaluationCase, EvaluationDataset, EvaluationReport
from app.evaluation.runner import (
    DatasetError,
    check_same_questions,
    find_unknown_ids,
    load_dataset,
    run_evaluation,
    save_report,
)
from app.core.config import settings
from app.models.document import RetrievalResult
from app.retrieval import dense

# The real benchmarks committed to the repo. parents[2] climbs
# tests/ -> backend/ -> project root, so this works from any working directory.
EVAL_DIR = Path(__file__).resolve().parents[2] / "data" / "eval"
REAL_DATASET = EVAL_DIR / "retrieval_dataset_v1.json"
# Same questions, ground truth remapped to the cleaned-v1 chunks (Step 7).
CLEANED_DATASET = EVAL_DIR / "retrieval_dataset_cleaned_v1.json"

# Ten filler IDs that are never relevant, used to pad ranked lists.
NOISE = [f"noise-p1-c{i}" for i in range(10)]


def _case(**overrides: object) -> dict:
    """A valid case as raw JSON-like data; overrides replace single fields."""
    case = {
        "id": "eval-001",
        "question": "What is AC-2 Account Management?",
        "category": "exact_identifier",
        "relevant_vector_ids": ["nist-sp-800-53-r5-p46-c1"],
        "expected_sources": ["nist-sp-800-53-r5.pdf"],
    }
    # | merges dicts; keys in overrides win.
    return case | overrides


def _result(vector_id: str, score: float = 0.5) -> RetrievalResult:
    """A minimal RetrievalResult; only vector_id matters for scoring."""
    return RetrievalResult(
        vector_id=vector_id,
        score=score,
        text=f"text of {vector_id}",
        source="nist-sp-800-53-r5.pdf",
        page_number=1,
        chunk_index=0,
    )


def _fake_retriever(ranked_ids_by_question: dict[str, list[str]], calls: list | None = None):
    """Build a retriever that returns pre-chosen IDs per question (no network).

    calls: Optional list that records every (query, top_k) the runner sends.
    """

    # A nested function "closes over" the dict above; it has dense.retrieve's signature.
    def fake_retrieve(query: str, top_k: int, namespace: str | None = None) -> list[RetrievalResult]:
        if calls is not None:
            calls.append((query, top_k, namespace))
        return [_result(vector_id) for vector_id in ranked_ids_by_question[query][:top_k]]

    return fake_retrieve


# --- Dataset / case validation -----------------------------------------------

def test_valid_case_is_accepted() -> None:
    # model_validate builds a model from a dict and runs every validator.
    case = EvaluationCase.model_validate(_case())

    assert case.id == "eval-001"
    assert case.needs_review is False  # default when the field is omitted


def test_case_accepts_multiple_relevant_chunks() -> None:
    case = EvaluationCase.model_validate(
        _case(relevant_vector_ids=["nist-sp-800-53-r5-p46-c1", "nist-sp-800-53-r5-p46-c2"])
    )

    assert len(case.relevant_vector_ids) == 2


def test_empty_relevant_id_list_is_rejected() -> None:
    # pytest.raises passes only if the block raises this error type.
    with pytest.raises(ValidationError):
        EvaluationCase.model_validate(_case(relevant_vector_ids=[]))


def test_duplicate_relevant_ids_are_rejected() -> None:
    with pytest.raises(ValidationError, match="duplicates"):
        EvaluationCase.model_validate(_case(relevant_vector_ids=["a-p1-c0", "a-p1-c0"]))


# parametrize runs the same test once per value in the list.
@pytest.mark.parametrize(
    "overrides",
    [
        {"id": "case-1"},             # wrong ID format
        {"category": "defintion"},    # misspelled category
        {"question": ""},             # empty question
    ],
)
def test_invalid_case_fields_are_rejected(overrides: dict) -> None:
    with pytest.raises(ValidationError):
        # ** unpacks the dict into keyword arguments for _case().
        EvaluationCase.model_validate(_case(**overrides))


def test_duplicate_case_ids_are_rejected() -> None:
    with pytest.raises(ValidationError, match="Duplicate evaluation case IDs"):
        EvaluationDataset.model_validate({"version": "v1", "cases": [_case(), _case()]})


def test_load_dataset_parses_a_valid_file(tmp_path: Path) -> None:
    # tmp_path: a fresh temporary folder pytest creates for this test only.
    path = tmp_path / "dataset.json"
    # json.dumps turns Python dicts/lists into JSON text.
    path.write_text(json.dumps({"version": "v1", "cases": [_case(), _case(id="eval-002")]}), encoding="utf-8")

    dataset = load_dataset(path)

    assert dataset.version == "v1"
    assert [case.id for case in dataset.cases] == ["eval-001", "eval-002"]


@pytest.mark.parametrize(
    "content",
    [
        "{not valid json",                             # broken JSON syntax
        json.dumps({"version": "v1", "cases": []}),    # no cases
        json.dumps({"cases": [_case()]}),              # missing version
    ],
)
def test_malformed_dataset_is_rejected(tmp_path: Path, content: str) -> None:
    path = tmp_path / "dataset.json"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(DatasetError, match="Invalid dataset"):
        load_dataset(path)


def test_missing_dataset_file_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="Cannot read"):
        load_dataset(tmp_path / "does-not-exist.json")


def test_committed_benchmark_is_valid() -> None:
    # Guards the real benchmark file against accidental breakage.
    dataset = load_dataset(REAL_DATASET)

    assert len(dataset.cases) == 25


# --- Benchmark versions (baseline vs cleaned ground truth) -------------------------

def test_cleaned_benchmark_asks_exactly_the_same_questions() -> None:
    original = load_dataset(REAL_DATASET)
    cleaned = load_dataset(CLEANED_DATASET)

    # Same IDs, question texts and categories, in the same order.
    check_same_questions(original, cleaned)
    # Declares the corpus its chunk IDs belong to; baseline-v1 IDs stay untouched.
    assert cleaned.namespace == "cleaned-v1"
    assert original.namespace is None
    assert cleaned.version != original.version


def _two_case_dataset(**case_overrides: object) -> EvaluationDataset:
    """A dataset whose second case can be altered to break comparability."""
    return EvaluationDataset.model_validate(
        {"version": "v2", "cases": [_case(), _case(id="eval-002", question="Q2") | case_overrides]}
    )


def test_same_questions_with_different_chunk_ids_are_accepted() -> None:
    remapped = _two_case_dataset(relevant_vector_ids=["nist-sp-800-53-r5-p46-c0"])

    check_same_questions(_two_case_dataset(), remapped)  # no error raised


@pytest.mark.parametrize(
    "changed",
    [
        {"id": "eval-003"},                 # different question ID
        {"question": "Q2 reworded"},        # different question text
        {"category": "semantic"},           # different category
    ],
)
def test_changed_question_set_is_rejected(changed: dict) -> None:
    with pytest.raises(DatasetError, match="same questions"):
        check_same_questions(_two_case_dataset(), _two_case_dataset(**changed))


def test_unknown_ground_truth_ids_are_reported() -> None:
    dataset = _two_case_dataset(relevant_vector_ids=["doc-p1-c0", "doc-p9-c9"])
    known = {"nist-sp-800-53-r5-p46-c1", "doc-p1-c0"}

    # Only the ID missing from the (cleaned) corpus is reported.
    assert find_unknown_ids(dataset, known) == ["doc-p9-c9"]


# --- Metrics ---------------------------------------------------------------------

def test_recall_at_1_hit_when_relevant_is_first() -> None:
    rank = first_relevant_rank(["good", "x", "y"], {"good"})

    assert rank == 1
    assert is_hit_at_k(rank, 1)


def test_recall_at_1_miss_but_recall_at_3_hit() -> None:
    # The AC-2 example: appendix table first, real control second.
    rank = first_relevant_rank(["appendix", "ac-2-control", "ia-4"], {"ac-2-control"})

    assert rank == 2
    assert not is_hit_at_k(rank, 1)
    assert is_hit_at_k(rank, 3)
    assert is_hit_at_k(rank, 5)


def test_recall_at_5_hit_and_recall_at_3_miss() -> None:
    # NOISE[:4] = four irrelevant results, so "good" lands at rank 5.
    rank = first_relevant_rank(NOISE[:4] + ["good"], {"good"})

    assert rank == 5
    assert not is_hit_at_k(rank, 3)
    assert is_hit_at_k(rank, 5)


def test_recall_at_10_hit_only_at_depth_10() -> None:
    rank = first_relevant_rank(NOISE[:9] + ["good"], {"good"})

    assert rank == 10
    assert not is_hit_at_k(rank, 5)
    assert is_hit_at_k(rank, 10)


def test_any_of_several_relevant_ids_counts_and_first_one_wins() -> None:
    # Two acceptable chunks; the earlier one (rank 2) decides the rank.
    rank = first_relevant_rank(["x", "chunk-b", "chunk-a"], {"chunk-a", "chunk-b"})

    assert rank == 2


def test_results_beyond_depth_are_ignored() -> None:
    rank = first_relevant_rank(NOISE + ["good"], {"good"}, depth=10)

    assert rank is None  # "good" sits at position 11


@pytest.mark.parametrize(("rank", "expected"), [(1, 1.0), (2, 0.5), (4, 0.25), (None, 0.0)])
def test_reciprocal_rank(rank: int | None, expected: float) -> None:
    assert reciprocal_rank(rank) == expected


def test_missing_relevant_result_is_never_a_hit() -> None:
    assert not is_hit_at_k(None, 10)


def test_summarize_averages_multiple_questions() -> None:
    # Ranks for four questions: first, second, fourth, not found.
    summary = summarize([1, 2, 4, None])

    assert summary.question_count == 4
    assert summary.recall_at_k == {1: 0.25, 3: 0.5, 5: 0.75, 10: 0.75}
    # pytest.approx compares floats with a small tolerance.
    assert summary.mrr == pytest.approx((1.0 + 0.5 + 0.25 + 0.0) / 4)


def test_summarize_empty_group_returns_zeros() -> None:
    summary = summarize([])

    assert summary.question_count == 0
    assert summary.mrr == 0.0


# --- Runner ----------------------------------------------------------------------

# Q1's relevant chunk is ranked first; Q2's is ranked second.
# [*NOISE] unpacks the noise list into the new list.
RANKINGS = {"Q1": ["good-1", *NOISE], "Q2": [NOISE[0], "good-2", *NOISE[1:]]}


# A fixture: tests that name "dataset" as a parameter receive this object.
@pytest.fixture
def dataset() -> EvaluationDataset:
    """Two questions in two categories."""
    return EvaluationDataset.model_validate(
        {
            "version": "test-v1",
            "cases": [
                _case(id="eval-001", question="Q1", relevant_vector_ids=["good-1"]),
                _case(id="eval-002", question="Q2", category="semantic", relevant_vector_ids=["good-2"]),
            ],
        }
    )


def test_runner_scores_each_question_and_aggregates(dataset: EvaluationDataset) -> None:
    calls: list = []

    report = run_evaluation(dataset, retrieve_fn=_fake_retriever(RANKINGS, calls), top_k=10)

    # One retrieval per question, top 10; an explicit retrieve_fn gets no namespace.
    assert calls == [("Q1", 10, None), ("Q2", 10, None)]
    assert [question.first_relevant_rank for question in report.questions] == [1, 2]
    assert report.overall.recall_at_k[1] == 0.5
    assert report.overall.recall_at_k[3] == 1.0
    assert report.overall.mrr == pytest.approx(0.75)  # (1.0 + 0.5) / 2
    # Per-category groups: each category holds one question here.
    assert report.per_category["exact_identifier"].mrr == 1.0
    assert report.per_category["semantic"].mrr == 0.5
    # Diagnostics mark which retrieved item was the relevant one.
    assert report.questions[1].retrieved[1].is_relevant is True
    assert report.dataset_version == "test-v1"


def test_runner_uses_existing_dense_retriever_by_default(
    dataset: EvaluationDataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The runner must import the real dense retriever, not a copy of it.
    assert runner.retrieve is dense.retrieve

    calls: list = []
    # Swap the `retrieve` name inside runner.py for a fake (restored after the test).
    monkeypatch.setattr(runner, "retrieve", _fake_retriever(RANKINGS, calls))

    run_evaluation(dataset)  # no retrieve_fn -> falls back to `retrieve`

    assert len(calls) == 2


def test_runner_defaults_to_configured_baseline_namespace(
    dataset: EvaluationDataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list = []
    monkeypatch.setattr(settings, "pinecone_namespace", "baseline-v1")
    monkeypatch.setattr(runner, "retrieve", _fake_retriever(RANKINGS, calls))

    report = run_evaluation(dataset)

    # The default path passes the configured namespace to the real retriever.
    assert {call[2] for call in calls} == {"baseline-v1"}
    assert report.pinecone_namespace == "baseline-v1"


def test_runner_uses_requested_namespace(dataset: EvaluationDataset, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list = []
    monkeypatch.setattr(runner, "retrieve", _fake_retriever(RANKINGS, calls))

    report = run_evaluation(dataset, namespace="cleaned-v1")

    assert {call[2] for call in calls} == {"cleaned-v1"}
    # The report records which corpus was measured.
    assert report.pinecone_namespace == "cleaned-v1"
    assert report.retriever == "dense / pinecone / cleaned-v1"


def test_runner_refuses_dataset_built_for_another_namespace(dataset: EvaluationDataset) -> None:
    # model_copy(update=...) = a copy of the fixture with only "namespace" changed.
    cleaned_dataset = dataset.model_copy(update={"namespace": "cleaned-v1"})

    with pytest.raises(ValueError, match="is for namespace 'cleaned-v1', not 'baseline-v1'"):
        run_evaluation(cleaned_dataset, retrieve_fn=_fake_retriever(RANKINGS), namespace="baseline-v1")


def test_runner_rejects_top_k_below_largest_recall_k(dataset: EvaluationDataset) -> None:
    with pytest.raises(ValueError, match="top_k must be at least 10"):
        run_evaluation(dataset, retrieve_fn=_fake_retriever(RANKINGS), top_k=5)


# --- Serialization -------------------------------------------------------------

def test_report_round_trips_through_json(dataset: EvaluationDataset, tmp_path: Path) -> None:
    report = run_evaluation(dataset, retrieve_fn=_fake_retriever(RANKINGS), top_k=10)
    path = tmp_path / "results" / "run.json"  # "results" folder doesn't exist yet

    save_report(report, path)
    # Re-parse the saved JSON into the model: every field must survive.
    loaded = EvaluationReport.model_validate_json(path.read_text(encoding="utf-8"))

    assert loaded == report
    # JSON object keys are always strings, so K=1 is stored as "1".
    assert json.loads(path.read_text(encoding="utf-8"))["overall"]["recall_at_k"]["1"] == 0.5


def test_save_report_never_overwrites_existing_results(dataset: EvaluationDataset, tmp_path: Path) -> None:
    report = run_evaluation(dataset, retrieve_fn=_fake_retriever(RANKINGS), top_k=10)
    path = tmp_path / "run.json"
    path.write_text("historical result", encoding="utf-8")

    with pytest.raises(FileExistsError):
        save_report(report, path)

    assert path.read_text(encoding="utf-8") == "historical result"  # untouched


# --- Step 8: structured benchmark and namespaces --------------------------------------

STRUCTURED_DATASET = EVAL_DIR / "retrieval_dataset_structured_v1.json"


def test_structured_benchmark_must_be_run_against_structured_namespace() -> None:
    structured = load_dataset(STRUCTURED_DATASET)

    # Default namespace (baseline-v1) is refused: structured IDs mean nothing there.
    with pytest.raises(ValueError, match="is for namespace 'structured-v1'"):
        run_evaluation(structured, retrieve_fn=_fake_retriever(RANKINGS), namespace="baseline-v1")


def test_structured_namespace_is_used_only_when_explicitly_selected(
    dataset: EvaluationDataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list = []
    monkeypatch.setattr(settings, "pinecone_namespace", "baseline-v1")
    monkeypatch.setattr(runner, "retrieve", _fake_retriever(RANKINGS, calls))

    run_evaluation(dataset)                              # no namespace -> baseline stays the default
    run_evaluation(dataset, namespace="structured-v1")   # explicit choice

    assert [call[2] for call in calls] == ["baseline-v1"] * 2 + ["structured-v1"] * 2
