"""Answer one question end to end: retrieve -> rerank -> top-5 -> LLM -> citations (Step 11).

    question -> validate -> Step 10 reranked retrieval (hybrid top-20 + reranker)
             -> top-5 evidence -> numbered context -> grounded prompt
             -> ONE LLM call -> validate [n] markers -> map to trusted metadata
             -> RAGAnswer (+ token usage + latency)

FastAPI and scripts call `answer_question`; nothing here knows about HTTP.
"""

import logging
# partial: pre-fills some arguments of a function, giving a new function.
from functools import partial
from time import perf_counter
from typing import Callable

from app.generation.citations import resolve_citations
from app.generation.context import (
    ABSTENTION_MESSAGE,
    EVIDENCE_TOP_K,
    SYSTEM_PROMPT,
    build_context,
    build_user_prompt,
    to_sources,
)
from app.generation.llm import LLMProvider, OpenRouterLLMProvider
from app.generation.models import Latency, RAGAnswer, TokenUsage
from app.models.document import RetrievalResult
from app.retrieval import reranked

logger = logging.getLogger(__name__)

# Longest accepted question. Benchmark questions are ~40-110 characters; this
# leaves room for detailed questions but blocks pasting whole documents.
MAX_QUESTION_CHARS = 1000

# Type hint for "a function taking (query, top_k=...) and returning results".
RetrieveFn = Callable[..., list[RetrievalResult]]

# The Step 10 pipeline with its tested fallback ON: if only the reranker fails,
# answers still come from the hybrid ranking (logged; retrieval_method="hybrid").
default_retrieve: RetrieveFn = partial(reranked.retrieve, fallback_to_hybrid=True)


def validate_question(question: str) -> str:
    """Strip whitespace and reject empty, overly long or undecodable questions (ValueError)."""
    cleaned = question.strip()
    if not cleaned:
        raise ValueError("Question must not be empty")
    if len(cleaned) > MAX_QUESTION_CHARS:
        raise ValueError(f"Question is too long ({len(cleaned)} characters; maximum {MAX_QUESTION_CHARS})")
    try:
        # JSON may contain half of a two-part character (a "lone surrogate" such as
        # \ud800). Python accepts it, but it cannot be sent to any provider. The API
        # calls this function before counting the query, so the client gets a 422 and
        # keeps its quota (Step 15A.1). Arabic, Chinese, emoji etc. encode normally.
        cleaned.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("Question contains invalid characters") from exc
    return cleaned


def answer_question(
    question: str,
    retrieve_fn: RetrieveFn | None = None,
    llm: LLMProvider | None = None,
) -> RAGAnswer:
    """Answer `question` from the top-5 reranked chunks, with trusted citations.

    retrieve_fn / llm: None = the real Step 10 retrieval / OpenRouter model.
    Tests pass fakes, so no network is used.
    Raises ValueError (bad question), retrieval errors (embedding/Pinecone)
    and GenerationError (LLM failure). Never retries, never switches model.
    """
    cleaned = validate_question(question)
    llm = llm or OpenRouterLLMProvider()

    started = perf_counter()
    # [:EVIDENCE_TOP_K] guards against a retriever that returns more than asked.
    evidence = (retrieve_fn or default_retrieve)(cleaned, top_k=EVIDENCE_TOP_K)[:EVIDENCE_TOP_K]
    retrieved = perf_counter()

    sources = to_sources(evidence)
    retrieval_method = evidence[0].retrieval_method if evidence else None
    if not sources:
        # Nothing to ground an answer on: abstain WITHOUT a paid LLM call.
        return RAGAnswer(
            question=cleaned, answer=ABSTENTION_MESSAGE, abstained=True, citations=[],
            retrieved_evidence=[], generation_model=llm.model, retrieval_method=retrieval_method,
            evidence_count=0, usage=TokenUsage(),
            latency=_latency(started, retrieved, retrieved, perf_counter()),
        )

    context = build_context(sources, [result.text for result in evidence])
    response = llm.generate(SYSTEM_PROMPT, build_user_prompt(cleaned, context))
    generated = perf_counter()

    answer, citations, invalid_ids = resolve_citations(response.text, sources)
    if invalid_ids:
        # Not silent: logged here and returned in invalid_citation_ids.
        logger.warning("Removed citations to unknown sources %s (only 1-%d supplied)", invalid_ids, len(sources))
    # Abstention = the agreed sentence and no citation (a partial answer that
    # also mentions what is missing still has citations).
    abstained = not citations and ABSTENTION_MESSAGE.rstrip(".").lower() in answer.lower()
    if not citations and not abstained:
        logger.warning("Answer has no citations and is not an abstention")

    return RAGAnswer(
        question=cleaned,
        answer=answer,
        abstained=abstained,
        citations=citations,
        retrieved_evidence=sources,
        invalid_citation_ids=invalid_ids,
        # The requested (configured) model; the provider verified it served this one.
        generation_model=llm.model,
        retrieval_method=retrieval_method,
        evidence_count=len(sources),
        finish_reason=response.finish_reason,
        usage=TokenUsage(
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            total_tokens=response.total_tokens,
            reasoning_tokens=response.reasoning_tokens,
            cost=response.cost,
        ),
        latency=_latency(started, retrieved, generated, perf_counter()),
    )


def _latency(started: float, retrieved: float, generated: float, finished: float) -> Latency:
    """Convert perf_counter timestamps (seconds) into millisecond durations."""
    return Latency(
        retrieval_ms=round((retrieved - started) * 1000, 1),
        generation_ms=round((generated - retrieved) * 1000, 1),
        total_ms=round((finished - started) * 1000, 1),
    )
