"""Hybrid retrieval followed by reranking (Step 10).

    question -> hybrid.retrieve (dense top-20 + BM25 top-20, RRF k=60) -> hybrid top-20
             -> reranker scores each (question, chunk) pair -> reordered -> top-K

The hybrid stage is the UNCHANGED Step 9 configuration; only the final
ordering differs. The reranker sees exactly the 20 best hybrid candidates
(the same depth hybrid uses per retriever), chosen before any Step 10 run.
"""

import logging
from functools import lru_cache
# perf_counter: a high-resolution clock for measuring elapsed time.
from time import perf_counter

from app.models.document import RetrievalResult
# Imported as a module so tests could monkeypatch hybrid.retrieve if needed.
from app.retrieval import hybrid
from app.retrieval.dense import DEFAULT_TOP_K
from app.retrieval.hybrid import DEFAULT_CANDIDATE_DEPTH, RetrieveFn
from app.retrieval.reranker import PineconeReranker, Reranker, RerankError, rerank_results

logger = logging.getLogger(__name__)

# Hybrid candidates handed to the reranker (= Step 9 candidate depth, not tuned).
DEFAULT_RERANK_CANDIDATES = DEFAULT_CANDIDATE_DEPTH


# lru_cache(maxsize=1): build ONE reranker per process and reuse its client.
@lru_cache(maxsize=1)
def get_default_reranker() -> Reranker:
    """The configured production reranker (Pinecone bge-reranker-v2-m3)."""
    return PineconeReranker()


def retrieve(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    candidate_count: int = DEFAULT_RERANK_CANDIDATES,
    reranker: Reranker | None = None,
    hybrid_fn: RetrieveFn | None = None,
    fallback_to_hybrid: bool = False,
) -> list[RetrievalResult]:
    """Retrieve hybrid candidates, rerank them, return the best top_k.

    query: Natural-language question.
    top_k: Results returned (1-50).
    candidate_count: Hybrid results passed to the reranker; raised to top_k if smaller.
    reranker / hybrid_fn: None = Pinecone reranker / Step 9 hybrid. Tests pass fakes.
    fallback_to_hybrid: If True and the RERANKER fails, log a warning and return
        the hybrid ranking unchanged (results keep retrieval_method="hybrid", so
        callers can see no reranking happened). If False (evaluation runs), the
        RerankError propagates: a benchmark must never silently measure hybrid.
        Failures of the hybrid stage itself are never hidden.
    """
    count = max(candidate_count, top_k)

    started = perf_counter()
    # Hybrid validates the query/top_k (via BM25) before any paid call.
    candidates = (hybrid_fn or hybrid.retrieve)(query, top_k=count)
    retrieved = perf_counter()

    try:
        results = rerank_results(query, candidates, reranker or get_default_reranker(), top_k=top_k)
    except RerankError as exc:
        if not fallback_to_hybrid:
            raise
        # Not silent: the reason is logged, and results are visibly un-reranked.
        logger.warning("Reranking failed, returning the hybrid ranking unchanged: %s", exc)
        return candidates[:top_k]

    finished = perf_counter()
    # Seconds * 1000 = milliseconds.
    logger.info(
        "hybrid %.0f ms + rerank %.0f ms = %.0f ms for %d candidates",
        (retrieved - started) * 1000, (finished - retrieved) * 1000,
        (finished - started) * 1000, len(candidates),
    )
    return results
