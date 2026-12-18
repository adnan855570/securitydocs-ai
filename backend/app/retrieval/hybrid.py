"""Hybrid retrieval: dense (meaning) + lexical BM25 (exact words), fused with RRF (Step 9).

                 ┌── lexical BM25 top-20 (offline, structured-v1 chunks) ──┐
    question ────┤                                                          ├── RRF ── top-K
                 └── dense top-20 (Pinecone namespace structured-v1) ───────┘

Both sides search the SAME 2,922 structured chunks, identified by the same
vector IDs, so a chunk found by both is merged into one result.

Candidate depth 20: each retriever contributes its top 20 (twice the
evaluation depth of 10). A chunk ranked e.g. #15 by dense and #2 by BM25 can
still reach the final top 10, while chunks deeper than 20 add almost nothing
under RRF anyway (1/(60+20) is tiny). Chosen once, not tuned on the benchmark.
"""

from collections.abc import Callable, Sequence
from functools import partial

from app.models.document import RetrievalResult
# Imported as modules (not functions) so tests can monkeypatch dense.retrieve.
from app.retrieval import dense, lexical
from app.retrieval.dense import DEFAULT_TOP_K, RetrievalError
from app.retrieval.fusion import DEFAULT_RRF_K, reciprocal_rank_fusion
from app.retrieval.lexical import STRUCTURED_NAMESPACE

# Results requested from EACH retriever before fusion.
DEFAULT_CANDIDATE_DEPTH = 20

# Shape of a retriever: (question, top_k=...) -> ranked RetrievalResults.
RetrieveFn = Callable[..., list[RetrievalResult]]


def retrieve(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    candidate_depth: int = DEFAULT_CANDIDATE_DEPTH,
    rrf_k: int = DEFAULT_RRF_K,
    dense_fn: RetrieveFn | None = None,
    lexical_fn: RetrieveFn | None = None,
) -> list[RetrievalResult]:
    """Retrieve with dense + BM25 and fuse the two rankings with RRF.

    query: Natural-language question.
    top_k: Number of fused results returned (1-50).
    candidate_depth: Results fetched from each retriever before fusion;
        raised to top_k if smaller, so top_k results are always possible.
    rrf_k: RRF rank constant (see app.retrieval.fusion).
    dense_fn / lexical_fn: Retrievers to fuse. None = dense on structured-v1
        and BM25 on the structured corpus. Tests pass fakes (no network).
    """
    depth = max(candidate_depth, top_k)
    # Lexical runs FIRST: it is free and validates the query/top_k, so a bad
    # request fails before the paid embedding call.
    lexical_results = (lexical_fn or lexical.retrieve)(query, top_k=depth)
    # partial() pre-fills namespace=: dense must search the SAME chunks as BM25.
    # Resolved here (not as a default argument) so tests can patch dense.retrieve.
    dense_search = dense_fn or partial(dense.retrieve, namespace=STRUCTURED_NAMESPACE)
    dense_results = dense_search(query, top_k=depth)
    return fuse_results(dense_results, lexical_results, top_k=top_k, rrf_k=rrf_k)


def fuse_results(
    dense_results: Sequence[RetrievalResult],
    lexical_results: Sequence[RetrievalResult],
    top_k: int,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[RetrievalResult]:
    """Fuse two ranked result lists into the top_k hybrid results (pure, no network).

    Each output is a COPY of the chunk's result with score = RRF score and the
    diagnostics filled in: retrieval_method="hybrid", dense/lexical rank and score
    (None for the list that did not return the chunk).
    """
    # Lookup tables: vector ID -> result, one per retriever.
    dense_by_id = {result.vector_id: result for result in dense_results}
    lexical_by_id = {result.vector_id: result for result in lexical_results}
    _check_same_chunks(dense_by_id, lexical_by_id)

    fused = reciprocal_rank_fusion(
        {
            "dense": [result.vector_id for result in dense_results],
            "lexical": [result.vector_id for result in lexical_results],
        },
        k=rrf_k,
    )

    hybrid_results = []
    # Slicing [:top_k] keeps only the best fused items.
    for item in fused[:top_k]:
        dense_hit = dense_by_id.get(item.item_id)      # None if dense missed it
        lexical_hit = lexical_by_id.get(item.item_id)  # None if BM25 missed it
        # Metadata is identical on both sides (checked above); prefer the dense
        # copy because it is the record actually stored in Pinecone.
        base = dense_hit or lexical_hit
        hybrid_results.append(
            # model_copy(update=...) returns a NEW object; inputs stay unchanged.
            base.model_copy(update={
                "score": item.score,
                "retrieval_method": "hybrid",
                # .get() returns None when that retriever didn't rank the chunk.
                "dense_rank": item.ranks.get("dense"),
                "dense_score": dense_hit.score if dense_hit else None,
                "lexical_rank": item.ranks.get("lexical"),
                "lexical_score": lexical_hit.score if lexical_hit else None,
            })
        )
    return hybrid_results


def _check_same_chunks(
    dense_by_id: dict[str, RetrievalResult], lexical_by_id: dict[str, RetrievalResult]
) -> None:
    """Fail loudly if one vector ID has different text on the two sides.

    That would mean the local corpus no longer matches structured-v1 (e.g. the
    chunker changed), and fusing the two lists would mix different chunks.
    """
    # dict.keys() & dict.keys() = set intersection: IDs found by both retrievers.
    for vector_id in dense_by_id.keys() & lexical_by_id.keys():
        if dense_by_id[vector_id].text != lexical_by_id[vector_id].text:
            raise RetrievalError(
                f"Chunk '{vector_id}' differs between Pinecone and the local lexical corpus; "
                "rebuild consistency is broken"
            )
