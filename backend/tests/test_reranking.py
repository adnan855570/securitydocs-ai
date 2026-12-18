"""Tests for reranking (app.retrieval.reranker) and hybrid + reranker (app.retrieval.reranked).

Everything here is offline: rerankers are small fakes, the Pinecone client is a
fake object with only an `inference.rerank` method, and hybrid retrieval is a
fake function. No OpenRouter, Pinecone or PDF access.
"""

import logging
from pathlib import Path
# SimpleNamespace: a quick object with attributes, used to fake SDK responses.
from types import SimpleNamespace

import pytest
from pinecone.errors import PineconeError, PineconeTimeoutError

from app.evaluation.models import EvaluationDataset, EvaluationReport
from app.evaluation.runner import run_evaluation
from app.models.document import RetrievalResult
from app.retrieval import reranked
from app.retrieval.reranker import (
    DEFAULT_RERANK_MODEL,
    PineconeReranker,
    RerankError,
    rerank_results,
)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "data" / "eval" / "results"


# --- Helpers -------------------------------------------------------------------------

def _candidate(vector_id: str, rank: int, text: str | None = None, **extra) -> RetrievalResult:
    """A hybrid result at 1-based `rank`, with an RRF-like score and diagnostics."""
    return RetrievalResult(
        vector_id=vector_id,
        text=text or f"text of {vector_id}",
        score=1 / (60 + rank),              # RRF-like score, decreasing with rank
        source="nist-sp-800-53-r5.pdf",
        page_number=46,
        page_end=47,
        chunk_index=0,
        chunking="structured",
        section="3.1",
        control_id="AC-2",
        retrieval_method="hybrid",
        dense_rank=rank,
        dense_score=0.8,
        lexical_rank=rank + 1,
        lexical_score=12.5,
        **extra,  # e.g. control_enhancement="AC-2(1)"
    )


def _candidates(*ids: str) -> list[RetrievalResult]:
    """Hybrid candidates in the given order (first = hybrid #1)."""
    # enumerate(start=1) gives each ID its 1-based hybrid rank.
    return [_candidate(vector_id, rank) for rank, vector_id in enumerate(ids, start=1)]


class FakeReranker:
    """Scores each document from a {text: score} table; records every call."""

    name = "fake/table"

    def __init__(self, scores_by_text: dict[str, float], default: float = 0.0) -> None:
        self.scores_by_text = scores_by_text
        self.default = default
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query: str, documents) -> list[float]:
        self.calls.append((query, list(documents)))
        # .get(text, default): unknown texts get the default score.
        return [self.scores_by_text.get(text, self.default) for text in documents]


class FailingReranker:
    """A reranker whose provider is down."""

    name = "fake/failing"

    def score(self, query: str, documents) -> list[float]:
        raise RerankError("provider timed out")


def _fake_hybrid(results: list[RetrievalResult], calls: list | None = None):
    """A hybrid retriever returning fixed results (no network)."""

    def fake(query: str, top_k: int) -> list[RetrievalResult]:
        if calls is not None:
            calls.append((query, top_k))
        if not query.strip():
            raise ValueError("Query must not be empty")  # like the real BM25 side
        return results[:top_k]

    return fake


def _fake_pinecone(response=None, error: Exception | None = None, calls: list | None = None):
    """A fake Pinecone client exposing ONLY inference.rerank (no index access at all)."""

    def rerank(**kwargs):
        if calls is not None:
            calls.append(kwargs)
        if error is not None:
            raise error
        return response

    return SimpleNamespace(inference=SimpleNamespace(rerank=rerank))


def _response(*index_score_pairs: tuple[int, float]):
    """A fake RerankResult: data ordered best first, each with its input index."""
    data = [SimpleNamespace(index=index, score=score) for index, score in index_score_pairs]
    return SimpleNamespace(model=DEFAULT_RERANK_MODEL, data=data, usage=SimpleNamespace(rerank_units=1))


# --- rerank_results: ordering --------------------------------------------------------

def test_candidates_are_sorted_by_reranker_score() -> None:
    reranker = FakeReranker({"text of a": 0.1, "text of b": 0.9, "text of c": 0.5})

    results = rerank_results("q", _candidates("a", "b", "c"), reranker, top_k=3)

    assert [result.vector_id for result in results] == ["b", "c", "a"]
    assert [result.score for result in results] == [0.9, 0.5, 0.1]


def test_correct_candidate_low_in_hybrid_list_moves_to_first() -> None:
    # The answer was hybrid #8; the reranker reads it with the question and promotes it.
    ids = [f"other-{n}" for n in range(7)] + ["answer"]
    reranker = FakeReranker({"text of answer": 0.99}, default=0.2)

    results = rerank_results("q", _candidates(*ids), reranker, top_k=5)

    assert results[0].vector_id == "answer"
    assert results[0].hybrid_rank == 8


def test_correct_candidate_already_first_stays_first() -> None:
    reranker = FakeReranker({"text of answer": 0.9}, default=0.1)

    results = rerank_results("q", _candidates("answer", "x", "y"), reranker, top_k=3)

    assert results[0].vector_id == "answer"
    assert results[0].hybrid_rank == 1


def test_missing_candidate_can_never_appear() -> None:
    # Candidate-generation failure: the answer is not in the hybrid list,
    # so no reranker score can bring it back.
    results = rerank_results("q", _candidates("x", "y"), FakeReranker({}, default=0.5), top_k=10)

    assert "answer" not in {result.vector_id for result in results}


def test_ties_keep_the_hybrid_order() -> None:
    # All scores equal: the verified hybrid order is the tie-break.
    results = rerank_results("q", _candidates("c", "a", "b"), FakeReranker({}, default=0.5), top_k=3)

    assert [result.vector_id for result in results] == ["c", "a", "b"]


def test_reranking_is_deterministic() -> None:
    candidates = _candidates("a", "b", "c", "d")
    reranker = FakeReranker({"text of d": 0.7, "text of b": 0.7, "text of a": 0.2})

    assert rerank_results("q", candidates, reranker, 4) == rerank_results("q", candidates, reranker, 4)


def test_top_k_limits_the_output() -> None:
    results = rerank_results("q", _candidates("a", "b", "c"), FakeReranker({}, default=0.5), top_k=2)

    assert len(results) == 2


def test_one_candidate_is_reranked() -> None:
    results = rerank_results("q", _candidates("only"), FakeReranker({"text of only": 0.3}), top_k=5)

    assert [(r.vector_id, r.score, r.hybrid_rank) for r in results] == [("only", 0.3, 1)]


# --- rerank_results: diagnostics and metadata ----------------------------------------

def test_metadata_and_retrieval_diagnostics_are_preserved() -> None:
    candidate = _candidate("ac-2", 3, control_enhancement="AC-2(1)", csf_category="PR.AA")
    filler = _candidates("x", "y")

    results = rerank_results("q", [*filler, candidate], FakeReranker({candidate.text: 0.9}), top_k=1)
    top = results[0]

    # Citation and structure metadata, needed for Step 11 citations.
    assert (top.vector_id, top.text, top.source, top.page_number, top.page_end) == (
        "ac-2", candidate.text, "nist-sp-800-53-r5.pdf", 46, 47
    )
    assert (top.section, top.control_id, top.control_enhancement, top.csf_category) == (
        "3.1", "AC-2", "AC-2(1)", "PR.AA"
    )
    # Dense and lexical diagnostics are copied unchanged.
    assert (top.dense_rank, top.dense_score, top.lexical_rank, top.lexical_score) == (3, 0.8, 4, 12.5)


def test_rerank_diagnostics_are_added_without_overwriting_rrf() -> None:
    candidates = _candidates("a", "b")
    rrf_of_b = candidates[1].score

    results = rerank_results("q", candidates, FakeReranker({"text of b": 0.8, "text of a": 0.4}), top_k=2)
    top = results[0]

    assert top.retrieval_method == "reranked"
    assert top.score == 0.8                 # the reranker's score
    assert top.hybrid_rank == 2             # where it was before reranking
    assert top.hybrid_score == rrf_of_b     # the RRF score is kept, not lost


def test_inputs_are_not_modified() -> None:
    candidates = _candidates("a", "b")
    before = [candidate.model_copy() for candidate in candidates]

    rerank_results("q", candidates, FakeReranker({"text of b": 1.0}), top_k=2)

    assert candidates == before  # model_copy() in rerank_results made new objects


def test_reranker_receives_query_and_full_chunk_texts() -> None:
    reranker = FakeReranker({})
    candidates = [_candidate("a", 1, text="AC-2 ACCOUNT MANAGEMENT\nControl: Define and document ...")]

    rerank_results("What is AC-2?", candidates, reranker, top_k=1)

    assert reranker.calls == [("What is AC-2?", ["AC-2 ACCOUNT MANAGEMENT\nControl: Define and document ..."])]


# --- rerank_results: validation --------------------------------------------------------

@pytest.mark.parametrize("query", ["", "   "])
def test_empty_query_is_rejected_before_scoring(query: str) -> None:
    reranker = FakeReranker({})

    with pytest.raises(ValueError):
        rerank_results(query, _candidates("a"), reranker, top_k=1)
    assert reranker.calls == []


def test_empty_candidates_return_empty_without_calling_the_reranker() -> None:
    reranker = FakeReranker({})

    assert rerank_results("q", [], reranker, top_k=5) == []
    assert reranker.calls == []


def test_duplicate_candidates_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        rerank_results("q", _candidates("a", "a"), FakeReranker({}), top_k=2)


def test_invalid_top_k_is_rejected() -> None:
    with pytest.raises(ValueError):
        rerank_results("q", _candidates("a"), FakeReranker({}), top_k=0)


@pytest.mark.parametrize("bad_scores", [[0.5], [0.5, float("nan")], [0.5, "high"], [0.5, True]])
def test_unusable_scores_raise_rerank_error(bad_scores: list) -> None:
    # Wrong count, NaN, text or bool: none can be sorted meaningfully.
    class BadReranker:
        name = "fake/bad"

        def score(self, query, documents):
            return bad_scores

    with pytest.raises(RerankError):
        rerank_results("q", _candidates("a", "b"), BadReranker(), top_k=2)


# --- PineconeReranker (fake client, no network) -----------------------------------------

def test_pinecone_reranker_maps_scores_back_to_input_order() -> None:
    calls: list = []
    # API answers best first: document 2, then 0, then 1.
    client = _fake_pinecone(_response((2, 0.9), (0, 0.5), (1, 0.1)), calls=calls)

    scores = PineconeReranker(client=client).score("q", ["d0", "d1", "d2"])

    assert scores == [0.5, 0.1, 0.9]
    assert calls == [{
        "model": "bge-reranker-v2-m3", "query": "q",
        "documents": ["d0", "d1", "d2"], "return_documents": False,
    }]


def test_pinecone_reranker_skips_the_call_for_no_documents() -> None:
    calls: list = []

    assert PineconeReranker(client=_fake_pinecone(calls=calls)).score("q", []) == []
    assert calls == []


@pytest.mark.parametrize(
    "error",
    [PineconeTimeoutError("request timed out"), PineconeError("503 service unavailable")],
)
def test_provider_errors_and_timeouts_become_rerank_errors(error: Exception) -> None:
    reranker = PineconeReranker(client=_fake_pinecone(error=error))

    with pytest.raises(RerankError, match="Pinecone rerank failed"):
        reranker.score("q", ["d0"])


@pytest.mark.parametrize(
    "response",
    [
        SimpleNamespace(data=None),                  # no data at all
        _response((0, 0.9)),                         # one of two documents missing
        _response((0, 0.9), (0, 0.8)),               # same index twice
        _response((0, 0.9), (5, 0.8)),               # index out of range
    ],
)
def test_invalid_provider_responses_raise_rerank_error(response) -> None:
    with pytest.raises(RerankError):
        PineconeReranker(client=_fake_pinecone(response)).score("q", ["d0", "d1"])


def test_default_model_is_bge_reranker_v2_m3() -> None:
    reranker = PineconeReranker(client=_fake_pinecone())

    assert reranker.model == DEFAULT_RERANK_MODEL == "bge-reranker-v2-m3"
    assert reranker.name == "pinecone/bge-reranker-v2-m3"


# --- reranked.retrieve (hybrid + reranker pipeline) ---------------------------------------

def test_pipeline_reranks_the_hybrid_top_20() -> None:
    calls: list = []
    ids = [f"c{n}" for n in range(25)]
    reranker = FakeReranker({"text of c19": 1.0}, default=0.1)

    results = reranked.retrieve("q", top_k=10, reranker=reranker,
                                hybrid_fn=_fake_hybrid(_candidates(*ids), calls))

    # Hybrid was asked for exactly 20 candidates, and the reranker scored all 20.
    assert calls == [("q", reranked.DEFAULT_RERANK_CANDIDATES)] == [("q", 20)]
    assert len(reranker.calls[0][1]) == 20
    assert len(results) == 10
    assert results[0].vector_id == "c19"  # hybrid #20 promoted to #1


def test_pipeline_candidate_count_is_raised_to_top_k() -> None:
    calls: list = []

    reranked.retrieve("q", top_k=30, reranker=FakeReranker({}),
                      hybrid_fn=_fake_hybrid(_candidates("a"), calls))

    assert calls == [("q", 30)]


def test_reranker_failure_propagates_by_default() -> None:
    # Evaluation must never silently score hybrid results as "reranked".
    with pytest.raises(RerankError):
        reranked.retrieve("q", top_k=2, reranker=FailingReranker(),
                          hybrid_fn=_fake_hybrid(_candidates("a", "b", "c")))


def test_fallback_returns_hybrid_order_and_logs_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    # caplog is a built-in pytest fixture that captures log records.
    candidates = _candidates("a", "b", "c")

    with caplog.at_level(logging.WARNING, logger="app.retrieval.reranked"):
        results = reranked.retrieve("q", top_k=2, reranker=FailingReranker(),
                                    hybrid_fn=_fake_hybrid(candidates), fallback_to_hybrid=True)

    assert results == candidates[:2]                       # unchanged hybrid ranking
    assert all(result.retrieval_method == "hybrid" for result in results)  # visibly not reranked
    assert "Reranking failed" in caplog.text


def test_fallback_does_not_hide_hybrid_failures() -> None:
    def broken_hybrid(query: str, top_k: int) -> list[RetrievalResult]:
        raise RuntimeError("Pinecone search failed")

    with pytest.raises(RuntimeError):
        reranked.retrieve("q", reranker=FakeReranker({}), hybrid_fn=broken_hybrid, fallback_to_hybrid=True)


def test_blank_query_fails_before_the_reranker_is_called() -> None:
    reranker = FakeReranker({})

    with pytest.raises(ValueError):
        reranked.retrieve("  ", reranker=reranker, hybrid_fn=_fake_hybrid(_candidates("a")))
    assert reranker.calls == []


def test_empty_candidate_set_returns_empty() -> None:
    reranker = FakeReranker({})

    assert reranked.retrieve("q", reranker=reranker, hybrid_fn=_fake_hybrid([])) == []
    assert reranker.calls == []


# --- Evaluation integration and compatibility ----------------------------------------------

def test_evaluation_report_records_hybrid_and_reranked_ranks() -> None:
    dataset = EvaluationDataset.model_validate({
        "version": "t", "namespace": "structured-v1",
        "cases": [{"id": "eval-001", "question": "q", "category": "semantic",
                   "relevant_vector_ids": ["answer"], "expected_sources": ["x.pdf"]}],
    })

    def fake_reranked(query: str, top_k: int) -> list[RetrievalResult]:
        return reranked.retrieve(query, top_k=top_k, reranker=FakeReranker({"text of answer": 0.9}),
                                 hybrid_fn=_fake_hybrid(_candidates("x", "y", "answer")))

    report = run_evaluation(dataset, retrieve_fn=fake_reranked, namespace="structured-v1")
    first = report.questions[0].retrieved[0]

    assert report.questions[0].first_relevant_rank == 1
    assert (first.vector_id, first.hybrid_rank, first.dense_rank, first.lexical_rank) == ("answer", 3, 3, 4)


def test_cli_offers_reranked_only_on_structured_v1() -> None:
    from scripts.evaluate_retrieval import choose_retriever

    retrieve_fn, label, namespace = choose_retriever("reranked", None)
    assert (retrieve_fn, namespace) == (reranked.retrieve, "structured-v1")
    assert "bge-reranker-v2-m3" in label and "top-20" in label
    with pytest.raises(ValueError, match="structured-v1"):
        choose_retriever("reranked", "baseline-v1")


def test_old_retrieval_results_without_step10_fields_still_validate() -> None:
    # A Step 5-style dense result: no Step 9/10 diagnostics at all.
    old = RetrievalResult.model_validate({
        "vector_id": "doc-p1-c0", "text": "t", "score": 0.5,
        "source": "doc.pdf", "page_number": 1, "chunk_index": 0,
    })

    assert (old.retrieval_method, old.hybrid_rank, old.hybrid_score) == (None, None, None)


# sorted(glob) = a stable list of every saved result file, old and new.
@pytest.mark.parametrize("path", sorted(RESULTS_DIR.glob("*.json")), ids=lambda path: path.name)
def test_every_historical_result_file_still_loads(path: Path) -> None:
    report = EvaluationReport.model_validate_json(path.read_text(encoding="utf-8"))

    assert report.question_count == 25
