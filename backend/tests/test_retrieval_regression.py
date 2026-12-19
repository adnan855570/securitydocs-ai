"""Offline tests of the regression comparison (scripts/retrieval_regression.py). No network."""

from app.evaluation.e2e_runner import load_run
from app.models.document import RetrievalResult
from scripts.retrieval_regression import RAW, compare

# Record 0 = eval-001: 20 frozen chunks, first accepted chunk at rank 1.
RECORD = load_run(RAW).records[0]


def _results(method: str = "reranked") -> list[RetrievalResult]:
    """The frozen ranking of RECORD, as if the pipeline had returned it again."""
    return [RetrievalResult(vector_id=chunk.chunk_id, score=chunk.score, text="t", source="a.pdf", page_number=1,
                            document_type="pdf", chunk_index=0, retrieval_method=method)
            for chunk in RECORD.ranked_chunks]


def test_identical_ranking_is_reported_as_same() -> None:
    case = compare(RECORD, _results())
    assert case["top5_same"] and case["top20_same"] and case["reranked"]
    assert case["diff_positions"] == [] and case["max_score_diff"] == 0.0
    assert case["first_relevant_rank"] == case["frozen_first_relevant_rank"] == 1


def test_swapped_chunks_are_reported_with_their_positions() -> None:
    first, second, *rest = _results()
    case = compare(RECORD, [second, first, *rest])
    assert not case["top5_same"] and not case["top20_same"]
    assert case["diff_positions"] == [1, 2]
    assert case["max_score_diff"] == 0.0   # scores follow the chunk, not the position


def test_hybrid_fallback_cannot_pass_as_reranked() -> None:
    assert compare(RECORD, _results(method="hybrid"))["reranked"] is False
