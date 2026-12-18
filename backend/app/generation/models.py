"""Data models for grounded answer generation (Step 11).

The LLM only ever sees temporary source numbers ([1]..[5]). Everything a
citation says about a document (file, pages, control, section) comes from
OUR retrieval metadata, never from text the model wrote.
"""

from pydantic import BaseModel, Field


class SourceReference(BaseModel):
    """One evidence chunk given to the LLM, described by trusted metadata.

    Used both for `citations` (sources the answer actually cites) and for
    `retrieved_evidence` (every source supplied to the model).
    """

    # The temporary number shown to the model as [SOURCE n] and cited as [n].
    source_id: int = Field(ge=1)
    # Pinecone vector ID of the chunk, e.g. "nist-sp-800-53-r5-p46-s0".
    chunk_id: str
    # PDF filename, e.g. "nist-sp-800-53-r5.pdf", and its human-readable title.
    document: str
    document_title: str
    document_type: str = "pdf"
    page_number: int = Field(ge=1)
    # None = the chunk sits on one page only.
    page_end: int | None = None
    # Optional structure labels detected by the Step 8 chunker (None = absent).
    section: str | None = None
    section_title: str | None = None
    control_family: str | None = None
    control_id: str | None = None
    control_title: str | None = None
    control_enhancement: str | None = None
    csf_function: str | None = None
    csf_category: str | None = None
    # Position and score after reranking (rank 1 = best). retrieval_method tells
    # whether the reranker ran ("reranked") or the hybrid fallback was used.
    rerank_rank: int = Field(ge=1)
    rerank_score: float
    retrieval_method: str | None = None


class LLMResponse(BaseModel):
    """What any LLM provider returns: the text plus usage numbers it reported.

    Token counts and cost are None when the provider did not report them;
    we never estimate them ourselves.
    """

    text: str
    # The model that actually served the request, as reported by the provider.
    model: str
    finish_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    # Hidden "thinking" tokens (billed as output); should be 0 with reasoning off.
    reasoning_tokens: int | None = None
    # Provider-reported cost in USD (OpenRouter's usage.cost), if returned.
    cost: float | None = None


class TokenUsage(BaseModel):
    """Token accounting for one answer (None = not reported by the provider)."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    reasoning_tokens: int | None = None
    cost: float | None = None


class Latency(BaseModel):
    """Wall-clock timings in milliseconds."""

    # Hybrid retrieval + reranking (the Step 10 pipeline).
    retrieval_ms: float
    # The LLM call only (0 when no call was made).
    generation_ms: float
    total_ms: float


class RAGAnswer(BaseModel):
    """The full result of answering one question; also the API response body."""

    question: str
    # Answer text with inline markers like [1]; invalid markers already removed.
    answer: str
    # True when the model said the evidence could not answer the question.
    abstained: bool
    # ONLY the sources the answer cites, in order of first citation.
    citations: list[SourceReference]
    # Every source supplied to the model (cited or not), best first. Kept
    # separate so nobody mistakes "retrieved" for "supports the answer".
    retrieved_evidence: list[SourceReference]
    # Source numbers the model cited that were never supplied (removed from `answer`).
    invalid_citation_ids: list[int] = []
    generation_model: str
    # "reranked" normally; "hybrid" if the reranker failed and the fallback ran.
    retrieval_method: str | None = None
    evidence_count: int
    # Why the model stopped: "stop" = finished, "length" = hit max_tokens.
    finish_reason: str | None = None
    usage: TokenUsage
    latency: Latency


class QueryRequest(BaseModel):
    """Body of POST /api/query. Blank/too-long checks happen in the pipeline."""

    question: str
