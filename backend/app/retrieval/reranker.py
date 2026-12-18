"""Reranking: re-score retrieved candidates with a model that reads query + chunk TOGETHER (Step 10).

Dense retrieval embeds the question and each chunk SEPARATELY, then compares
two vectors. A cross-encoder reranker reads the (question, chunk) PAIR in one
model pass, so it can judge whether this chunk actually answers this question.
That is too slow to run over all 2,922 chunks, so it only re-orders the few
candidates hybrid retrieval already found:

    hybrid top-20  ->  reranker scores every (question, chunk) pair  ->  sort  ->  top-K

A reranker can only reorder what it receives: a chunk missing from the
candidates (a candidate-generation failure) can never be recovered here.

Provider: Pinecone Inference (same SDK and API key as our vector store, so no
new dependency or RAM-heavy local model), model "bge-reranker-v2-m3": BAAI's
open-weights cross-encoder, which could later be self-hosted unchanged.
"""

import logging
# math.isfinite rejects NaN and infinity, which would break sorting.
import math
from collections.abc import Sequence
# Protocol: describes an interface by its methods (see Reranker below).
from typing import Any, Protocol

from pinecone import Pinecone
from pinecone.errors import PineconeError

from app.models.document import RetrievalResult
# _safe_message redacts the API key from SDK error text (shared with the vector store).
from app.vectorstore.pinecone_store import VectorStoreError, _safe_message, get_pinecone_client

# Logger named after this module ("app.retrieval.reranker"); scripts can switch it to INFO.
logger = logging.getLogger(__name__)

# The ONE place the hosted reranking model is chosen (fixed before the Step 10 run).
DEFAULT_RERANK_MODEL = "bge-reranker-v2-m3"


class RerankError(Exception):
    """The reranker failed (timeout, provider error) or returned an unusable response.

    Messages never contain the API key.
    """


class Reranker(Protocol):
    """Interface every reranker implements.

    A Protocol is "duck typing with type hints": ANY class with a `name`
    attribute and a matching `score` method counts as a Reranker, without
    inheriting from this class. Tests use that to pass simple fakes.
    """

    # Short label stored in reports, e.g. "pinecone/bge-reranker-v2-m3".
    name: str

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """Return one relevance score per document, in the SAME order as `documents`."""
        ...  # "..." = no body: a Protocol only declares the signature.


class PineconeReranker:
    """Reranker backed by Pinecone's hosted inference API (a cross-encoder model)."""

    def __init__(self, model: str = DEFAULT_RERANK_MODEL, client: Pinecone | None = None) -> None:
        """model: Pinecone rerank model name. client: injected in tests (None = real client)."""
        self.model = model
        self.name = f"pinecone/{model}"
        # The real client is created on the first call, so building this object
        # needs no API key (useful in tests and offline scripts).
        self._client = client

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """Score each document against the query with ONE rerank API call."""
        if not documents:
            return []  # nothing to score: don't spend an API call
        client = self._client or self._connect()
        try:
            response = client.inference.rerank(
                model=self.model,
                query=query,
                # Plain strings: the SDK wraps each as {"text": ...} and scores that field.
                documents=list(documents),
                # We already hold the texts; we only need each one's index and score back.
                return_documents=False,
            )
        # Every Pinecone SDK error (timeout, auth, rate limit, 5xx...) subclasses PineconeError.
        except PineconeError as exc:
            # "from exc" keeps the original error attached for debugging.
            raise RerankError(f"Pinecone rerank failed: {_safe_message(exc)}") from exc

        scores = _scores_in_input_order(response, len(documents))
        # getattr(obj, name, None) reads an attribute without crashing if it's missing.
        usage = getattr(response, "usage", None)
        logger.info(
            "reranked %d documents with %s (served by %s), rerank units: %s",
            len(documents), self.model, getattr(response, "model", "?"),
            getattr(usage, "rerank_units", "?"),
        )
        return scores

    def _connect(self) -> Pinecone:
        """Create (once) and remember the Pinecone client."""
        try:
            self._client = get_pinecone_client()
        except VectorStoreError as exc:  # e.g. PINECONE_API_KEY missing
            raise RerankError(str(exc)) from exc
        return self._client


def _scores_in_input_order(response: Any, count: int) -> list[float]:
    """Turn Pinecone's best-first results back into one score per INPUT document.

    The API returns documents sorted by score, each carrying the `index` it had
    in our request; we put every score back at that index. Any missing,
    repeated or out-of-range index means the response is unusable.
    """
    data = getattr(response, "data", None)
    if data is None:
        raise RerankError("Rerank response has no 'data' field")

    # [None] * count = a list of `count` empty slots, filled below.
    scores: list[float | None] = [None] * count
    for ranked in data:
        index = getattr(ranked, "index", None)
        # isinstance(x, int) also rejects None; the chained comparison checks the range.
        if not isinstance(index, int) or not 0 <= index < count or scores[index] is not None:
            raise RerankError(f"Rerank response has an invalid or repeated document index: {index!r}")
        scores[index] = getattr(ranked, "score", None)

    if any(score is None for score in scores):
        raise RerankError(f"Rerank response scored {sum(s is not None for s in scores)} of {count} documents")
    return scores  # type: ignore[return-value]  (no None left, checked above)


def rerank_results(
    query: str,
    candidates: Sequence[RetrievalResult],
    reranker: Reranker,
    top_k: int,
) -> list[RetrievalResult]:
    """Reorder hybrid candidates by reranker relevance and return the best top_k.

    candidates: Hybrid results, best first (their position = hybrid rank).
    Returns COPIES with score = reranker score, retrieval_method="reranked",
    and hybrid_rank / hybrid_score holding the pre-reranking position and RRF
    score. Dense/lexical diagnostics and all citation metadata are kept as-is.
    """
    if not query or not query.strip():
        raise ValueError("Query must not be empty")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if not candidates:
        return []  # no candidates: nothing to rerank (and no API call)

    ids = [candidate.vector_id for candidate in candidates]
    # A set drops duplicates; if it is shorter, some chunk appears twice.
    if len(set(ids)) != len(ids):
        raise ValueError("Candidates contain duplicate vector IDs")

    # The reranker reads the question and each FULL chunk text together,
    # unlike dense retrieval where they are embedded independently.
    scores = reranker.score(query, [candidate.text for candidate in candidates])
    _check_scores(scores, len(candidates))

    # Sort candidate POSITIONS (0, 1, 2...): highest score first; on an exact
    # tie the earlier hybrid position wins, so ties keep the verified hybrid order.
    order = sorted(range(len(candidates)), key=lambda position: (-scores[position], position))

    return [
        # model_copy(update=...) returns a NEW object; the hybrid results stay unchanged.
        candidates[position].model_copy(update={
            "score": scores[position],
            "retrieval_method": "reranked",
            "hybrid_rank": position + 1,                    # positions are 0-based, ranks 1-based
            "hybrid_score": candidates[position].score,     # the RRF score, not overwritten
        })
        for position in order[:top_k]
    ]


def _check_scores(scores: Sequence[float], count: int) -> None:
    """Reject a reranker output that can't be sorted safely (any provider)."""
    if len(scores) != count:
        raise RerankError(f"Reranker returned {len(scores)} scores for {count} candidates")
    for score in scores:
        # bool is a subclass of int in Python, so exclude it explicitly.
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise RerankError(f"Reranker returned an invalid score: {score!r}")
