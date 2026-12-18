"""Tests for the Step 12 end-to-end evaluation: datasets, runner, resume, metrics, review, report.

All offline. Retrieval runs through the REAL reranked.retrieve with a fake hybrid
retriever and a fake reranker; generation goes through the REAL answer_question
with a FakeLLM that records the prompts it would have sent. Files go to pytest's
tmp_path (a fresh temporary folder per test).
"""

import json
import statistics
from functools import partial
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.evaluation.e2e_metrics import (
    Ratio,
    abstention_outcome,
    category_summaries,
    citation_completeness,
    citation_correctness,
    citation_validity,
    cost_summary,
    fact_coverage,
    failure_counts,
    faithfulness,
    is_semantic_abstention,
    latency_summary,
    percentile,
    reachability,
    suggest_failure,
    token_summary,
)
from app.evaluation.e2e_models import (
    CitationReview,
    ClaimReview,
    E2ECase,
    E2EDataset,
    FactReview,
    QuestionReview,
    RawRecord,
    RawRun,
    ReviewFile,
    UnsupportedCase,
)
from app.evaluation.e2e_report import build_review_template, compute_metrics, render_report, validate_review
from app.evaluation.e2e_runner import (
    BenchmarkItem,
    benchmark_items,
    load_e2e_dataset,
    load_run,
    load_unsupported_dataset,
    new_run,
    run_benchmark,
    run_case,
    same_settings,
    save_run,
)
from app.evaluation.evidence import load_anchors
from app.evaluation.runner import load_dataset
from app.generation.context import ABSTENTION_MESSAGE
from app.generation.llm import GenerationError
from app.generation.models import LLMResponse, RAGAnswer
from app.generation.pipeline import answer_question
from app.models.document import RetrievalResult
from app.retrieval import reranked
from app.retrieval.dense import RetrievalError

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "data" / "eval"
E2E_DATASET = EVAL_DIR / "generation" / "e2e_dataset_v1.json"
UNSUPPORTED = EVAL_DIR / "generation" / "unsupported_dataset_v1.json"
MODEL = "google/gemini-3.1-flash-lite"


# --- Helpers -------------------------------------------------------------------------------

def _candidate(vector_id: str, rank: int) -> RetrievalResult:
    """A hybrid candidate at 1-based `rank` (what hybrid.retrieve would return)."""
    return RetrievalResult(
        vector_id=vector_id, text=f"text of {vector_id}", score=1 / (60 + rank),
        source="nist-sp-800-53-r5.pdf", page_number=40 + rank, chunk_index=0, chunking="structured",
        retrieval_method="hybrid", dense_rank=rank, lexical_rank=rank,
    )


# 20 hybrid candidates "c01".."c20" (f"{n:02d}" pads to two digits).
POOL = [_candidate(f"c{n:02d}", n) for n in range(1, 21)]


class TableReranker:
    """Fake reranker: scores from a {chunk text: score} table, 0.0 otherwise.

    All-zero scores keep the hybrid order (ties keep hybrid order in rerank_results).
    """

    name = "fake/table"

    def __init__(self, scores: dict[str, float] | None = None) -> None:
        self.scores = scores or {}

    def score(self, query: str, documents) -> list[float]:
        return [self.scores.get(text, 0.0) for text in documents]


def _retrieve(reranker: TableReranker | None = None, pool: list[RetrievalResult] = POOL):
    """The real Step 10 pipeline (fallback ON, as in Step 11) on a fake hybrid pool."""
    def fake_hybrid(query: str, top_k: int) -> list[RetrievalResult]:
        return pool[:top_k]
    return partial(reranked.retrieve, reranker=reranker or TableReranker(), hybrid_fn=fake_hybrid,
                   fallback_to_hybrid=True)


class FakeLLM:
    """Stands in for Gemini: records every prompt, returns a canned answer."""

    def __init__(self, text: str = "Accounts are managed [1].", cost: float | None = 0.0003) -> None:
        self.model = MODEL
        self.text = text
        self.cost = cost
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        self.calls.append((system_prompt, user_prompt))
        return LLMResponse(text=self.text, model=MODEL, finish_reason="stop", input_tokens=1000,
                           output_tokens=50, total_tokens=1050, reasoning_tokens=0, cost=self.cost)


class FailingLLM(FakeLLM):
    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        self.calls.append((system_prompt, user_prompt))
        raise GenerationError("Generation request timed out", kind="timeout")


def _item(item_id: str = "eval-001", accepted: tuple[str, ...] = ("c03",), answerable: bool = True) -> BenchmarkItem:
    return BenchmarkItem(item_id, "What is AC-2 Account Management?",
                         "exact_identifier" if answerable else None, answerable, accepted if answerable else ())


def _record(record_id: str = "eval-001", **fields) -> RawRecord:
    """A minimal raw record; **fields overrides any field."""
    values = dict(id=record_id, question="q?", category="list", expected_answerable=True, status="ok",
                  started_utc="2026-10-22T10:00:00Z", process_first_query=False)
    return RawRecord(**(values | fields))


def _answer(text: str = "Accounts are managed [1].", cost: float | None = 0.0003) -> RAGAnswer:
    """A real RAGAnswer produced by the Step 11 pipeline with fakes."""
    return answer_question("What is AC-2?", retrieve_fn=_retrieve(), llm=FakeLLM(text, cost))


def _empty_run() -> RawRun:
    return RawRun(version="e2e-raw-v1", generation_model=MODEL, temperature=0.0, max_output_tokens=600,
                  reasoning_effort="none", evidence_top_k=5, candidate_depth=20, dataset_version="e2e-v1",
                  dataset_sha256="a" * 64, unsupported_version="unsupported-v1", unsupported_sha256="b" * 64,
                  created_utc="2026-10-22T10:00:00Z")


def _claim(support: str = "YES", citations: tuple[str, ...] = ("SUPPORTED",), requires: bool = True) -> ClaimReview:
    """A reviewed claim whose citations have the given support judgments."""
    return ClaimReview(claim="x", requires_citation=requires, supported_by_evidence=support,
                       citations=[CitationReview(citation_id=n, chunk_id=f"c0{n}", support=s)
                                  for n, s in enumerate(citations, start=1)])


def _case(case_id: str = "eval-001", **fields) -> dict:
    """A valid answerable case as a dict; **fields overrides any field."""
    values = dict(id=case_id, question="q?", category="list", reference_answer="A reference answer.",
                  required_facts=[{"id": "F1", "fact": "a fact"}],
                  evidence_anchors=[{"source": "x.pdf", "page": 1, "quote": "a long enough quote"}],
                  accepted_chunk_ids=["x-p1-s0"])
    return values | fields


# --- Frozen datasets ---------------------------------------------------------------------------

def test_e2e_dataset_asks_the_25_benchmark_questions_with_rubrics() -> None:
    dataset = load_e2e_dataset(E2E_DATASET)
    structured = load_dataset(EVAL_DIR / "retrieval_dataset_structured_v1.json")

    # Same IDs, questions and categories, in the same order, as the retrieval benchmark.
    assert [(c.id, c.question, c.category) for c in dataset.cases] == \
           [(c.id, c.question, c.category) for c in structured.cases]
    assert len(dataset.cases) == 25
    assert all(case.expected_answerable is True and case.required_facts and case.reference_answer
               for case in dataset.cases)
    assert {"answer_status", "required_fact", "faithfulness", "citation_support", "failure_classification"} \
        <= dataset.scoring_rules.keys()


def test_e2e_dataset_copies_anchors_and_accepted_ids_exactly() -> None:
    # The Step 8 files stay the single source of evidence; Step 12 only copies them.
    dataset = load_e2e_dataset(E2E_DATASET)
    anchors = {case.id: case.evidence for case in load_anchors(EVAL_DIR / "evidence_anchors_v1.json").cases}
    structured = {c.id: c.relevant_vector_ids
                  for c in load_dataset(EVAL_DIR / "retrieval_dataset_structured_v1.json").cases}

    for case in dataset.cases:
        assert case.evidence_anchors == anchors[case.id]
        assert case.accepted_chunk_ids == structured[case.id]


def test_unsupported_dataset_schema_and_combined_benchmark() -> None:
    unsupported = load_unsupported_dataset(UNSUPPORTED)
    items = benchmark_items(load_e2e_dataset(E2E_DATASET), unsupported)

    assert len(unsupported.cases) == 5
    assert all(case.expected_answerable is False and case.rationale for case in unsupported.cases)
    assert len(items) == 30 and len({item.id for item in items}) == 30
    assert [item.expected_answerable for item in items] == [True] * 25 + [False] * 5


@pytest.mark.parametrize("bad", [
    dict(required_facts=[]),                                                               # no facts
    dict(required_facts=[{"id": "F1", "fact": "a fact"}, {"id": "F1", "fact": "other"}]),  # duplicate fact ID
    dict(expected_answerable=False),                                                       # wrong answerability
    dict(reference_answer=""),                                                             # empty reference
])
def test_invalid_answerable_case_is_rejected(bad: dict) -> None:
    with pytest.raises(ValidationError):
        E2ECase(**_case(**bad))


def test_duplicate_question_ids_are_rejected() -> None:
    with pytest.raises(ValidationError, match="Duplicate"):
        E2EDataset(version="t", namespace="structured-v1", cases=[_case(), _case()])


def test_unsupported_case_must_be_unanswerable_with_its_own_id_format() -> None:
    with pytest.raises(ValidationError):
        UnsupportedCase(id="unsup-001", question="q?", expected_answerable=True, topic="t", rationale="r")
    with pytest.raises(ValidationError):   # "eval-" IDs belong to the answerable set
        UnsupportedCase(id="eval-001", question="q?", topic="t", rationale="r")


# --- One question through the frozen pipeline ------------------------------------------------------

def test_run_case_gives_the_llm_exactly_the_step11_prompt() -> None:
    # The reranker reverses the hybrid order, so the top 5 are c20..c16.
    reranker = TableReranker({c.text: c.dense_rank for c in POOL})
    step12_llm, step11_llm = FakeLLM(), FakeLLM()

    record = run_case(_item(), True, retrieve_fn=_retrieve(reranker), llm=step12_llm)
    step11 = answer_question("What is AC-2 Account Management?", retrieve_fn=_retrieve(reranker), llm=step11_llm)

    # Identical prompts = identical evidence, order, context and question.
    assert step12_llm.calls == step11_llm.calls and len(step12_llm.calls) == 1
    assert [s.chunk_id for s in record.answer.retrieved_evidence] == ["c20", "c19", "c18", "c17", "c16"]
    assert [s.chunk_id for s in record.answer.retrieved_evidence] == [s.chunk_id for s in step11.retrieved_evidence]
    assert record.evidence_texts == ["text of c20", "text of c19", "text of c18", "text of c17", "text of c16"]
    assert len(record.ranked_chunks) == 20


@pytest.mark.parametrize("accepted, rank, top5, top10, top20", [
    (("c03",), 3, True, True, True),
    (("c07",), 7, False, True, True),
    (("c15", "c18"), 15, False, False, True),          # any accepted chunk counts; the first one decides
    (("not-a-candidate",), None, False, False, False),  # candidate-generation failure
])
def test_run_case_records_reachability_at_5_10_20(accepted, rank, top5, top10, top20) -> None:
    record = run_case(_item(accepted=accepted), False, retrieve_fn=_retrieve(), llm=FakeLLM())

    assert (record.first_accepted_rank, record.reached_top5, record.reached_top10, record.reached_top20) == \
           (rank, top5, top10, top20)
    assert [c.chunk_id for c in record.ranked_chunks if c.is_accepted] == [a for a in accepted if a != "not-a-candidate"]


def test_run_case_records_usage_cost_latency_and_cold_flag() -> None:
    record = run_case(_item(), True, retrieve_fn=_retrieve(), llm=FakeLLM(cost=0.00042))

    assert record.status == "ok" and record.process_first_query is True
    assert record.answer.usage.input_tokens == 1000 and record.answer.usage.cost == 0.00042
    assert record.answer.generation_model == MODEL
    # total = our retrieval timing + the rest of answer_question.
    assert record.total_ms >= record.retrieval_ms and record.generation_ms >= 0


def test_unsupported_question_has_no_reachability() -> None:
    record = run_case(_item("unsup-001", answerable=False), False, retrieve_fn=_retrieve(),
                      llm=FakeLLM(ABSTENTION_MESSAGE))

    assert record.reached_top5 is None and record.first_accepted_rank is None
    assert record.application_abstained is True and record.semantic_abstention is True


def test_generation_error_is_recorded_once_and_not_retried() -> None:
    llm = FailingLLM()
    record = run_case(_item(), False, retrieve_fn=_retrieve(), llm=llm)

    assert record.status == "error" and record.error_type == "GenerationError"
    assert len(llm.calls) == 1                                          # exactly one attempt, no retry
    assert record.answer is None and len(record.ranked_chunks) == 20   # retrieval evidence kept


def test_retrieval_error_is_recorded_without_any_llm_call() -> None:
    def broken(query: str, top_k: int):
        raise RetrievalError("Pinecone down")
    llm = FakeLLM()
    record = run_case(_item(), False, retrieve_fn=broken, llm=llm)

    assert record.status == "error" and record.error_type == "RetrievalError" and llm.calls == []


# --- Abstention -----------------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    (ABSTENTION_MESSAGE, True),
    (f"{ABSTENTION_MESSAGE} The Appendix C title is X [1].", True),               # abstention + cited context
    ("I could not establish that from the retrieved\nNIST/CISA evidence.", True),  # wrapped line
    ("i could not establish that from the retrieved nist/cisa evidence", True),    # case, no period
    ("I could not establish that.", False),                                        # not the frozen sentence
    ("Accounts are managed [1].", False),
])
def test_semantic_abstention_detection(text: str, expected: bool) -> None:
    assert is_semantic_abstention(text) is expected


def test_application_flag_and_semantic_abstention_can_disagree() -> None:
    # Step 11 sets abstained=False when the answer also cites something (the IA-2(1) pattern).
    llm = FakeLLM(f"{ABSTENTION_MESSAGE} The evidence only names the enhancement [1].")
    record = run_case(_item(), False, retrieve_fn=_retrieve(), llm=llm)

    assert record.application_abstained is False and record.semantic_abstention is True


@pytest.mark.parametrize("answerable, abstained, top5, expected", [
    (False, True, None, "TRUE_ABSTENTION"),
    (False, False, None, "FALSE_ANSWER"),
    (True, True, True, "FALSE_ABSTENTION"),
    (True, True, False, "RETRIEVAL_CONSTRAINED_ABSTENTION"),
    (True, False, True, "ANSWERED"),
])
def test_abstention_outcome(answerable: bool, abstained: bool, top5, expected: str) -> None:
    assert abstention_outcome(answerable, abstained, top5) == expected


# --- Automated metrics ----------------------------------------------------------------------------

def test_reachability_function() -> None:
    assert reachability(["a", "b", "c", "d", "e", "f"], {"f"}) == (6, {5: False, 10: True, 20: True})
    assert reachability(["a", "b"], {"z"}) == (None, {5: False, 10: False, 20: False})


def test_citation_validity_counts_removed_invalid_ids() -> None:
    # [7] was never supplied: Step 11 removes it and lists it in invalid_citation_ids.
    records = [_record(answer=_answer("A [1]. B [7].")), _record("eval-002", answer=_answer("C [2][3]."))]
    valid, invalid = citation_validity(records)

    assert str(valid) == "3/4 = 75.0%" and (invalid.numerator, invalid.denominator) == (1, 4)


@pytest.mark.parametrize("fields, expected", [
    (dict(reached_top20=False, reached_top5=False), "CANDIDATE_GENERATION"),
    (dict(reached_top20=True, reached_top5=False), "RANKING"),
    (dict(reached_top20=True, reached_top5=True), None),
    (dict(expected_answerable=False, semantic_abstention=True), "UNSUPPORTED_CORRECTLY_ABSTAINED"),
    (dict(expected_answerable=False, semantic_abstention=False), "GENERATION"),
])
def test_suggested_failure_from_reachability(fields: dict, expected) -> None:
    assert suggest_failure(_record(**fields)) == expected


def test_percentiles_use_linear_interpolation() -> None:
    assert percentile([1, 2, 3, 4], 50) == 2.5 == statistics.median([1, 2, 3, 4])
    assert percentile([5, 1, 3], 50) == 3 == statistics.median([5, 1, 3])   # unsorted input
    assert percentile([1, 2, 3, 4], 95) == pytest.approx(3.85)             # 3 + 0.85 * (4 - 3)
    assert percentile([7.0], 95) == 7.0 and percentile([], 50) is None


def test_latency_summary_separates_the_cold_first_query() -> None:
    records = [_record("q1", process_first_query=True, retrieval_ms=17000.0, generation_ms=3000.0, total_ms=20000.0),
               _record("q2", retrieval_ms=7000.0, generation_ms=2000.0, total_ms=9000.0),
               _record("q3", retrieval_ms=9000.0, generation_ms=4000.0, total_ms=13000.0),
               _record("q4", status="error")]   # errors have no timings and are skipped
    summary = latency_summary(records)

    assert summary["total_ms"]["cold"] == [20000.0]
    assert summary["total_ms"]["warm"] == {"n": 2, "mean": 11000.0, "p50": 11000.0, "p95": pytest.approx(12800.0)}
    assert summary["retrieval_ms"]["all"]["n"] == 3 and summary["generation_ms"]["all"]["mean"] == 3000.0


def test_token_and_cost_aggregation_with_missing_cost() -> None:
    records = [_record("q1", answer=_answer(cost=0.0003)), _record("q2", answer=_answer(cost=None)),
               _record("q3", status="error")]
    tokens, cost = token_summary(records), cost_summary(records)

    assert tokens["input_tokens"] == {"total": 2000, "mean": 1000.0, "reported": 2}
    assert tokens["total_tokens"]["total"] == 2100
    # The missing cost is reported as unavailable, never estimated or counted as 0 in the mean.
    assert cost == {"generation_calls": 2, "cost_reported": 1, "cost_unavailable": 1,
                    "total_usd": 0.0003, "mean_usd_per_call": 0.0003}


# --- Human-reviewed metrics ------------------------------------------------------------------------

def test_fact_coverage_and_pending_review() -> None:
    facts = [FactReview(fact_id="F1", expressed="YES"), FactReview(fact_id="F2", expressed="NO"),
             FactReview(fact_id="F3", expressed="YES")]
    assert str(fact_coverage(facts)) == "2/3 = 66.7%"
    # One undecided fact means the question is not scored yet (never guessed).
    assert fact_coverage([*facts[:2], FactReview(fact_id="F3")]) is None


def test_claim_support_partial_is_reported_separately() -> None:
    claims = [_claim("YES"), _claim("YES"), _claim("PARTIAL"), _claim("NO"), _claim("NEEDS_REVIEW")]
    result = faithfulness(claims)

    # Pending claims are excluded from the denominator and reported on their own.
    assert str(result["fully_supported"]) == "2/4 = 50.0%"
    assert str(result["partially_supported"]) == "1/4 = 25.0%"
    assert result["pending_review"].numerator == 1


def test_citation_correctness_with_partial_support() -> None:
    claims = [_claim(citations=("SUPPORTED", "PARTIAL")), _claim(citations=("UNSUPPORTED",)), _claim(citations=())]
    result = citation_correctness(claims)

    assert str(result["supported"]) == "1/3 = 33.3%"
    assert str(result["partial"]) == "1/3 = 33.3%" and str(result["unsupported"]) == "1/3 = 33.3%"


def test_citation_completeness_and_support_aware_completeness() -> None:
    claims = [
        _claim(citations=("SUPPORTED",)),
        _claim(citations=("UNSUPPORTED",)),              # cited, but wrongly
        _claim(citations=()),                            # uncited
        _claim(citations=(), requires=False),            # "the evidence does not mention X": not counted
    ]
    result = citation_completeness(claims)

    assert str(result["cited"]) == "2/3 = 66.7%"
    assert str(result["support_aware"]) == "1/3 = 33.3%"


def test_failure_classes_are_a_closed_set() -> None:
    QuestionReview(id="eval-001", primary_failure="RANKING", secondary_failures=["CITATION"])
    with pytest.raises(ValidationError):
        QuestionReview(id="eval-001", primary_failure="RANKINGG")
    with pytest.raises(ValidationError):
        CitationReview(citation_id=1, chunk_id="c01", support="MOSTLY")


def test_category_and_failure_aggregation() -> None:
    records = [_record("q1", category="list", reached_top5=True), _record("q2", category="list", reached_top5=False),
               _record("q3", category="semantic", reached_top5=True)]
    reviews = {
        "q1": QuestionReview(id="q1", answer_status="CORRECT", facts=[FactReview(fact_id="F1", expressed="YES")],
                             primary_failure=None),
        "q2": QuestionReview(id="q2", answer_status="PARTIALLY_CORRECT", primary_failure="RANKING",
                             facts=[FactReview(fact_id="F1", expressed="YES"), FactReview(fact_id="F2", expressed="NO")]),
        "q3": QuestionReview(id="q3", answer_status="INCORRECT", primary_failure="GENERATION",
                             secondary_failures=["CITATION"], facts=[FactReview(fact_id="F1", expressed="NO")]),
    }
    categories = category_summaries(records, reviews)
    failures = failure_counts(reviews.values())

    assert list(categories) == ["list", "semantic"]
    assert str(categories["list"]["reachability"][5]) == "1/2 = 50.0%"
    assert categories["list"]["mean_fact_coverage"] == 0.75   # mean of 1.0 and 0.5
    assert categories["list"]["answer_status"] == {"CORRECT": 1, "PARTIALLY_CORRECT": 1}
    assert failures["primary"] == {"RANKING": 1, "GENERATION": 1} and failures["secondary"] == {"CITATION": 1}


def test_ratio_keeps_its_denominator() -> None:
    assert str(Ratio(23, 25)) == "23/25 = 92.0%"
    assert Ratio(0, 0).value is None and str(Ratio(0, 0)) == "0/0 = n/a"


# --- Resume, checkpointing, overwrite protection ------------------------------------------------------

ITEMS = [_item("eval-001"), _item("eval-002"), _item("unsup-001", answerable=False)]


def _quiet(_: str) -> None:
    """Progress callback that prints nothing."""


def test_run_saves_after_every_question_and_resume_skips_saved_ones(tmp_path: Path) -> None:
    path = tmp_path / "raw.json"
    llm = FakeLLM()
    run_benchmark(ITEMS, _empty_run(), path, retrieve_fn=_retrieve(), llm=llm, progress=_quiet)
    assert len(llm.calls) == 3

    messages: list[str] = []
    resumed = run_benchmark(ITEMS, load_run(path), path, retrieve_fn=_retrieve(), llm=llm, progress=messages.append)

    assert len(llm.calls) == 3                       # nothing paid twice
    assert all("already saved, skipped" in message for message in messages)
    assert [r.id for r in resumed.records] == ["eval-001", "eval-002", "unsup-001"]
    # Only the first question run in the first process is the cold one.
    assert [r.process_first_query for r in resumed.records] == [True, False, False]


def test_crash_midway_keeps_completed_questions(tmp_path: Path) -> None:
    path = tmp_path / "raw.json"

    class CrashOnSecond(FakeLLM):
        def generate(self, system_prompt, user_prompt):
            if len(self.calls) == 1:
                raise KeyboardInterrupt   # e.g. the process is stopped during question 2
            return super().generate(system_prompt, user_prompt)

    with pytest.raises(KeyboardInterrupt):
        run_benchmark(ITEMS, _empty_run(), path, retrieve_fn=_retrieve(), llm=CrashOnSecond(), progress=_quiet)
    assert [r.id for r in load_run(path).records] == ["eval-001"]

    llm = FakeLLM()
    resumed = run_benchmark(ITEMS, load_run(path), path, retrieve_fn=_retrieve(), llm=llm, progress=_quiet)
    assert len(llm.calls) == 2 and [r.id for r in resumed.records] == ["eval-001", "eval-002", "unsup-001"]
    assert not (tmp_path / "raw.json.tmp").exists()    # the atomic write leaves no temporary file


def test_rerun_is_explicit_and_replaces_only_that_record(tmp_path: Path) -> None:
    path = tmp_path / "raw.json"
    run_benchmark(ITEMS, _empty_run(), path, retrieve_fn=_retrieve(), llm=FakeLLM(), progress=_quiet)

    llm = FakeLLM("A different answer [2].")
    run = run_benchmark(ITEMS, load_run(path), path, rerun_ids=frozenset({"eval-002"}), retrieve_fn=_retrieve(),
                        llm=llm, progress=_quiet)

    assert len(llm.calls) == 1 and len(run.records) == 3       # replaced, not duplicated
    assert run.records[1].answer.answer == "A different answer [2]."
    assert run.records[0].answer.answer == "Accounts are managed [1]."
    with pytest.raises(ValueError, match="Unknown"):
        run_benchmark(ITEMS, run, path, rerun_ids=frozenset({"eval-999"}), progress=_quiet)


def test_raw_run_rejects_duplicate_records() -> None:
    record = _record().model_dump()
    with pytest.raises(ValidationError, match="Duplicate"):
        RawRun.model_validate(_empty_run().model_dump() | {"records": [record, record]})


def test_saved_raw_run_round_trips_and_detects_changed_settings(tmp_path: Path) -> None:
    path = tmp_path / "raw.json"
    run = _empty_run().model_copy(update={"records": [_record(answer=_answer())]})
    save_run(run, path)

    assert load_run(path) == run
    assert same_settings(load_run(path), _empty_run())
    # A different dataset hash means a different benchmark: never resume into it.
    assert not same_settings(load_run(path), _empty_run().model_copy(update={"dataset_sha256": "c" * 64}))


def test_new_run_records_the_frozen_step11_settings() -> None:
    run = new_run(load_e2e_dataset(E2E_DATASET), "a" * 64, load_unsupported_dataset(UNSUPPORTED), "b" * 64, MODEL)

    assert (run.temperature, run.max_output_tokens, run.reasoning_effort, run.evidence_top_k, run.candidate_depth) \
        == (0.0, 600, "none", 5, 20)


def test_review_template_command_refuses_to_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import e2e_review   # imported here: only this test needs the script module

    existing = tmp_path / "review.json"
    existing.write_text("{}", encoding="utf-8")
    # monkeypatch.setattr swaps the module constant for this test only.
    monkeypatch.setattr(e2e_review, "REVIEW", existing)
    with pytest.raises(SystemExit, match="Refusing to overwrite"):
        e2e_review.cmd_template()
    assert existing.read_text(encoding="utf-8") == "{}"


# --- Review template, validation, metrics, report ----------------------------------------------------

def _small_run(tmp_path: Path) -> RawRun:
    """Two answerable questions + one unsupported, run through the real pipeline with fakes."""
    items = [_item("eval-001", ("c01",)), _item("eval-002", ("c09",)), _item("unsup-001", answerable=False)]
    answers = iter(["Accounts are managed [1]. Managers are assigned [2].",
                    f"{ABSTENTION_MESSAGE} Only a related title appears [1].", ABSTENTION_MESSAGE])

    class Scripted(FakeLLM):
        def generate(self, system_prompt, user_prompt):
            self.text = next(answers)   # next(): the following canned answer
            return super().generate(system_prompt, user_prompt)

    return run_benchmark(items, _empty_run(), tmp_path / "raw.json", retrieve_fn=_retrieve(),
                         llm=Scripted(), progress=_quiet)


def _dataset_for_small_run() -> E2EDataset:
    return E2EDataset(version="t", namespace="structured-v1", cases=[
        _case("eval-001", required_facts=[{"id": "F1", "fact": "accounts managed"},
                                          {"id": "F2", "fact": "managers assigned"}]),
        _case("eval-002"),
    ])


def test_review_template_prefills_only_deterministic_judgments(tmp_path: Path) -> None:
    run, dataset = _small_run(tmp_path), _dataset_for_small_run()
    review = build_review_template(run, dataset, "f" * 64)
    by_id = {q.id: q for q in review.questions}

    # Answered question: claims split per sentence, citations mapped to the real chunk IDs, all undecided.
    first = by_id["eval-001"]
    assert [c.claim for c in first.claims] == ["Accounts are managed [1].", "Managers are assigned [2]."]
    assert [(c.citations[0].citation_id, c.citations[0].chunk_id) for c in first.claims] == [(1, "c01"), (2, "c02")]
    assert first.answer_status == "NEEDS_REVIEW" and {f.expressed for f in first.facts} == {"NEEDS_REVIEW"}
    # Abstention + cited context is NOT pre-filled: a human decides.
    assert by_id["eval-002"].answer_status == "NEEDS_REVIEW" and by_id["eval-002"].suggested_failure == "RANKING"
    # Pure abstention on an unsupported question is deterministic.
    unsupported = by_id["unsup-001"]
    assert (unsupported.answer_status, unsupported.primary_failure, unsupported.claims) == \
           ("ABSTAINED", "UNSUPPORTED_CORRECTLY_ABSTAINED", [])
    assert review.status == "TEMPLATE" and validate_review(review, run, dataset) == []


def test_validate_review_catches_inconsistent_judgments(tmp_path: Path) -> None:
    run, dataset = _small_run(tmp_path), _dataset_for_small_run()
    review = build_review_template(run, dataset, "f" * 64)
    first = review.questions[0]
    wrong_chunk = first.claims[0].model_copy(update={"citations": [CitationReview(citation_id=1, chunk_id="c05")]})
    broken = first.model_copy(update={"answer_status": "CORRECT", "claims": [wrong_chunk]})
    review = review.model_copy(update={"status": "COMPLETE", "questions": [broken, *review.questions[1:]]})

    problems = validate_review(review, run, dataset)

    assert any("[1] is not chunk c05" in p for p in problems)
    assert any("CORRECT requires" in p for p in problems)
    assert any("NEEDS_REVIEW" in p for p in problems)


def test_metrics_and_report_from_a_completed_review(tmp_path: Path) -> None:
    run, dataset = _small_run(tmp_path), _dataset_for_small_run()
    review = ReviewFile(version="e2e-review-v1", raw_sha256="f" * 64, status="COMPLETE", questions=[
        QuestionReview(id="eval-001", answer_status="CORRECT", primary_failure=None,
                       facts=[FactReview(fact_id="F1", expressed="YES"), FactReview(fact_id="F2", expressed="YES")],
                       claims=[_claim(citations=("SUPPORTED",)), _claim("PARTIAL", citations=("PARTIAL",))]),
        QuestionReview(id="eval-002", answer_status="ABSTAINED", primary_failure="RANKING",
                       facts=[FactReview(fact_id="F1", expressed="NO")],
                       claims=[_claim(citations=("SUPPORTED",))]),
        QuestionReview(id="unsup-001", answer_status="ABSTAINED", primary_failure="UNSUPPORTED_CORRECTLY_ABSTAINED"),
    ])
    m = compute_metrics(run, review)

    assert str(m["answer_correctness"]) == "1/2 = 50.0%"
    assert str(m["answerable"]["reachability"][5]) == "1/2 = 50.0%"     # c09 is reranked #9
    assert str(m["unsupported_abstention_accuracy"]) == "1/1 = 100.0%" and str(m["false_answer_rate"]) == "0/1 = 0.0%"
    assert m["retrieval_constrained_abstentions"] == ["eval-002"]
    assert m["abstention_flag_disagreements"] == ["eval-002"]           # cited abstention
    assert str(m["faithfulness"]["fully_supported"]) == "2/3 = 66.7%"
    assert m["cost"]["generation_calls"] == 3

    report = render_report(dataset, run, review, {"raw": "r", "dataset": "d", "unsupported": "u"})
    assert "AUTOMATED" in report and "HUMAN-REVIEWED" in report
    assert "Reachability@5 (what the LLM sees): 1/2 = 50.0%" in report
    assert "README-ready summary" in report and "Unsupported abstention accuracy: 1/1 = 100.0%" in report


# --- Compatibility -----------------------------------------------------------------------------------------

def test_step11_smoke_answers_fit_the_raw_record_model() -> None:
    smoke = json.loads((EVAL_DIR / "generation" / "step11_smoke_v1.json").read_text(encoding="utf-8"))
    for answer in smoke["answers"]:
        record = _record(answer=RAGAnswer.model_validate(answer))
        assert record.answer.generation_model == MODEL
