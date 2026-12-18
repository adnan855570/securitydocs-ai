"""Tests for RRF (app.retrieval.fusion) and hybrid retrieval (app.retrieval.hybrid).

Dense retrieval is always FAKE here (no OpenRouter, no Pinecone): either a
fake function passed as dense_fn, or dense.retrieve monkeypatched.
"""

import pytest

from app.models.document import RetrievalResult
from app.retrieval import dense, hybrid
from app.retrieval.dense import RetrievalError
from app.retrieval.fusion import DEFAULT_RRF_K, reciprocal_rank_fusion
from app.retrieval.hybrid import DEFAULT_CANDIDATE_DEPTH, fuse_results


def _result(vector_id: str, score: float = 0.5, text: str | None = None, **extra) -> RetrievalResult:
    """A minimal retrieval result; text defaults to one derived from the ID."""
    return RetrievalResult(
        vector_id=vector_id,
        text=text or f"text of {vector_id}",
        score=score,
        source="nist-sp-800-53-r5.pdf",
        page_number=10,
        chunk_index=0,
        **extra,  # e.g. control_id="IA-2"
    )


def _fake_retriever(ids: list[str], calls: list | None = None):
    """A retriever returning fixed IDs in order (scores descending), no network.

    calls: Optional list recording every (query, top_k) it receives.
    """

    # A nested function "closes over" ids and calls from the outer function.
    def fake(query: str, top_k: int) -> list[RetrievalResult]:
        if calls is not None:
            calls.append((query, top_k))
        return [_result(vid, score=1.0 - rank / 100) for rank, vid in enumerate(ids[:top_k])]

    return fake


# --- RRF math ----------------------------------------------------------------------

def test_rrf_default_constant_is_the_standard_60() -> None:
    assert DEFAULT_RRF_K == 60


def test_rrf_score_is_sum_of_reciprocal_ranks() -> None:
    fused = reciprocal_rank_fusion({"dense": ["a", "b"], "lexical": ["b", "a"]}, k=60)

    scores = {item.item_id: item.score for item in fused}
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)


def test_rrf_merges_an_item_found_by_both_lists_into_one_entry() -> None:
    fused = reciprocal_rank_fusion({"dense": ["a", "b"], "lexical": ["a", "c"]})

    assert [item.item_id for item in fused].count("a") == 1
    assert fused[0].item_id == "a"
    assert fused[0].ranks == {"dense": 1, "lexical": 1}


def test_item_in_only_one_list_keeps_that_lists_contribution() -> None:
    fused = reciprocal_rank_fusion({"dense": ["a"], "lexical": ["b", "c"]}, k=60)
    by_id = {item.item_id: item for item in fused}

    assert by_id["a"].score == pytest.approx(1 / 61)        # dense only
    assert by_id["a"].ranks == {"dense": 1}
    assert by_id["c"].score == pytest.approx(1 / 62)        # lexical only
    assert by_id["c"].ranks == {"lexical": 2}


def test_agreement_beats_a_single_top_rank() -> None:
    # "b" is #2 in both lists; "a" is #1 in only one: 2/62 > 1/61.
    fused = reciprocal_rank_fusion({"dense": ["a", "b"], "lexical": ["c", "b"]})

    assert fused[0].item_id == "b"


def test_rrf_ties_are_broken_by_best_rank_then_id() -> None:
    # "x" and "y" are both #1 in one list: equal scores and equal best ranks,
    # so the ID decides; "z" (#2 in both, higher sum) comes first.
    fused = reciprocal_rank_fusion({"dense": ["y", "z"], "lexical": ["x", "z"]})

    assert [item.item_id for item in fused] == ["z", "x", "y"]


def test_rrf_is_deterministic() -> None:
    lists = {"dense": ["a", "b", "c"], "lexical": ["c", "d", "a"]}

    assert reciprocal_rank_fusion(lists) == reciprocal_rank_fusion(lists)


def test_repeated_item_in_one_list_counts_once_at_its_best_rank() -> None:
    fused = reciprocal_rank_fusion({"dense": ["a", "a"]}, k=60)

    assert fused[0].score == pytest.approx(1 / 61)


def test_larger_k_shrinks_the_gap_between_ranks() -> None:
    def gap(k: int) -> float:
        # Unpacking: the fused list has exactly two items here.
        first, second = reciprocal_rank_fusion({"dense": ["a", "b"]}, k=k)
        return first.score - second.score

    assert gap(1) > gap(60)


def test_negative_k_is_rejected() -> None:
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"dense": ["a"]}, k=-1)


def test_empty_lists_give_empty_fusion() -> None:
    assert reciprocal_rank_fusion({"dense": [], "lexical": []}) == []


# --- fuse_results (RetrievalResult level) --------------------------------------------

def test_fused_results_keep_metadata_and_add_diagnostics() -> None:
    dense_results = [
        _result("both", score=0.81, control_id="IA-2", control_enhancement="IA-2(1)"),
        _result("dense-only", score=0.80),
    ]
    lexical_results = [
        _result("lex-only", score=12.0),
        _result("both", score=9.5, control_id="IA-2", control_enhancement="IA-2(1)"),
    ]

    results = fuse_results(dense_results, lexical_results, top_k=3)
    by_id = {result.vector_id: result for result in results}

    both = by_id["both"]
    assert results[0].vector_id == "both"
    assert both.retrieval_method == "hybrid"
    assert both.score == pytest.approx(1 / 61 + 1 / 62)
    assert (both.dense_rank, both.dense_score) == (1, 0.81)
    assert (both.lexical_rank, both.lexical_score) == (2, 9.5)
    assert (both.control_id, both.control_enhancement, both.text) == ("IA-2", "IA-2(1)", "text of both")

    # A chunk found by one side only has None diagnostics for the other side.
    assert (by_id["dense-only"].lexical_rank, by_id["dense-only"].lexical_score) == (None, None)
    assert (by_id["lex-only"].dense_rank, by_id["lex-only"].dense_score) == (None, None)


def test_fuse_results_respects_top_k() -> None:
    results = fuse_results([_result("a"), _result("b")], [_result("c"), _result("d")], top_k=3)

    assert len(results) == 3


def test_fuse_results_does_not_modify_its_inputs() -> None:
    dense_results = [_result("a", score=0.9)]
    before = dense_results[0].model_copy()

    fuse_results(dense_results, [_result("a", score=7.0)], top_k=1)

    assert dense_results[0] == before  # model_copy produced new objects


def test_same_id_with_different_text_is_an_error() -> None:
    # Would mean Pinecone and the local corpus disagree about one chunk.
    with pytest.raises(RetrievalError, match="differs"):
        fuse_results([_result("a", text="old text")], [_result("a", text="new text")], top_k=1)


def test_one_empty_side_falls_back_to_the_other_ranking() -> None:
    # e.g. a punctuation-heavy query with no lexical tokens.
    results = fuse_results([_result("a"), _result("b")], [], top_k=2)

    assert [result.vector_id for result in results] == ["a", "b"]


# --- hybrid.retrieve ------------------------------------------------------------------

def test_hybrid_requests_candidate_depth_from_both_retrievers() -> None:
    dense_calls: list = []
    lexical_calls: list = []

    hybrid.retrieve(
        "IA-2(1)", top_k=10,
        dense_fn=_fake_retriever(["a"], dense_calls),
        lexical_fn=_fake_retriever(["b"], lexical_calls),
    )

    assert dense_calls == [("IA-2(1)", DEFAULT_CANDIDATE_DEPTH)]
    assert lexical_calls == [("IA-2(1)", DEFAULT_CANDIDATE_DEPTH)]


def test_candidate_depth_is_raised_to_top_k() -> None:
    calls: list = []

    hybrid.retrieve("q", top_k=30, dense_fn=_fake_retriever([], calls), lexical_fn=_fake_retriever([]))

    assert calls == [("q", 30)]


def test_hybrid_returns_top_k_fused_results() -> None:
    # f-strings in a comprehension: "d0", "d1", ... "d19".
    ids_dense = [f"d{i}" for i in range(20)]
    ids_lexical = [f"l{i}" for i in range(20)]

    results = hybrid.retrieve("q", top_k=10, dense_fn=_fake_retriever(ids_dense),
                              lexical_fn=_fake_retriever(ids_lexical))

    assert len(results) == 10
    assert all(result.retrieval_method == "hybrid" for result in results)


def test_hybrid_promotes_a_chunk_both_retrievers_found() -> None:
    results = hybrid.retrieve(
        "q", top_k=3,
        dense_fn=_fake_retriever(["dense-top", "shared"]),
        lexical_fn=_fake_retriever(["lexical-top", "shared"]),
    )

    assert results[0].vector_id == "shared"


def test_evaluation_report_records_hybrid_diagnostic_ranks() -> None:
    # Imported here: only this test needs the evaluation package.
    from app.evaluation.models import EvaluationDataset
    from app.evaluation.runner import run_evaluation

    dataset = EvaluationDataset.model_validate({
        "version": "t", "namespace": "structured-v1",
        "cases": [{"id": "eval-001", "question": "q", "category": "semantic",
                   "relevant_vector_ids": ["shared"], "expected_sources": ["x.pdf"]}],
    })

    # A hybrid retriever whose dense and lexical sides are both fakes.
    def fake_hybrid(query: str, top_k: int) -> list[RetrievalResult]:
        return hybrid.retrieve(query, top_k=top_k, dense_fn=_fake_retriever(["d", "shared"]),
                               lexical_fn=_fake_retriever(["shared"]))

    report = run_evaluation(dataset, retrieve_fn=fake_hybrid, namespace="structured-v1")
    first = report.questions[0].retrieved[0]

    assert report.questions[0].first_relevant_rank == 1
    assert (first.vector_id, first.dense_rank, first.lexical_rank) == ("shared", 2, 1)


def test_cli_refuses_lexical_or_hybrid_on_other_namespaces() -> None:
    from scripts.evaluate_retrieval import choose_retriever

    with pytest.raises(ValueError, match="structured-v1"):
        choose_retriever("hybrid", "cleaned-v1")
    # Dense keeps the runner's defaults (None = existing dense retriever).
    assert choose_retriever("dense", "cleaned-v1") == (None, None, "cleaned-v1")
    assert choose_retriever("lexical", None)[2] == "structured-v1"


def test_default_hybrid_uses_structured_v1_dense_and_validates_before_paying(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no injected retrievers, dense.retrieve is called on structured-v1."""
    seen: list = []

    def fake_dense(query: str, top_k: int, namespace: str | None = None) -> list[RetrievalResult]:
        seen.append(namespace)
        return [_result("x")]

    # monkeypatch replaces dense.retrieve for this test only (no paid call).
    monkeypatch.setattr(dense, "retrieve", fake_dense)

    results = hybrid.retrieve("q", top_k=1, lexical_fn=_fake_retriever(["x"]))
    assert seen == ["structured-v1"]
    assert results[0].vector_id == "x"

    # A blank query is rejected by the (real) lexical side before dense runs.
    seen.clear()
    with pytest.raises(ValueError):
        hybrid.retrieve("   ", top_k=1)
    assert seen == []
