"""Deterministic retrieval metrics: Recall@K and MRR.

Pure functions: no network, no files, no randomness. Same input -> same score,
which is what makes runs comparable across retriever versions.

Recall@K (as defined for this project):
    A question is "recalled at K" if AT LEAST ONE ground-truth relevant chunk
    appears among the first K retrieved results.
    Dataset Recall@K = recalled questions / total questions.

MRR (Mean Reciprocal Rank):
    For each question take the rank of the FIRST relevant result:
    rank 1 -> 1.0, rank 2 -> 0.5, rank 4 -> 0.25, not found -> 0.0.
    MRR = the average of those values over all questions.
"""

# Sequence/Collection: read-only list-like / set-like type hints.
from collections.abc import Collection, Sequence

from app.evaluation.models import MetricSummary

# The K values reported for every run.
RECALL_KS = (1, 3, 5, 10)

# How deep we look for the first relevant result (the "@10" in MRR@10).
EVALUATION_DEPTH = 10


def first_relevant_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: Collection[str],
    depth: int = EVALUATION_DEPTH,
) -> int | None:
    """Return the 1-based rank of the first relevant result, or None if absent.

    retrieved_ids: Vector IDs in ranked order (best first).
    relevant_ids: Ground-truth IDs; any of them counts as relevant.
    depth: Only the first `depth` results are considered.
    """
    # A set makes each "is it relevant?" check fast and order-independent.
    relevant = set(relevant_ids)
    # retrieved_ids[:depth] ignores results deeper than the evaluation depth;
    # enumerate(..., start=1) pairs each ID with its human rank 1, 2, 3...
    for rank, vector_id in enumerate(retrieved_ids[:depth], start=1):
        if vector_id in relevant:
            return rank  # stop at the FIRST hit; later hits don't matter
    return None


def is_hit_at_k(rank: int | None, k: int) -> bool:
    """True if the first relevant result is within the top k."""
    # None means "not found", which is never a hit.
    return rank is not None and rank <= k


def reciprocal_rank(rank: int | None) -> float:
    """1 / rank, or 0.0 when nothing relevant was retrieved."""
    return 0.0 if rank is None else 1.0 / rank


def summarize(ranks: Sequence[int | None], ks: Sequence[int] = RECALL_KS) -> MetricSummary:
    """Aggregate per-question first-relevant ranks into Recall@K and MRR.

    ranks: One entry per question (None = no relevant result within depth).
    """
    count = len(ranks)
    # An empty group has no meaningful score; report zeros instead of dividing by 0.
    if count == 0:
        return MetricSummary(question_count=0, recall_at_k={k: 0.0 for k in ks}, mrr=0.0)

    # Dict comprehension: for each K, count hits (True counts as 1) and divide.
    recall_at_k = {k: sum(is_hit_at_k(rank, k) for rank in ranks) / count for k in ks}
    mrr = sum(reciprocal_rank(rank) for rank in ranks) / count
    return MetricSummary(question_count=count, recall_at_k=recall_at_k, mrr=mrr)
