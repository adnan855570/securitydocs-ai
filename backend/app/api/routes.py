"""HTTP routes for asking questions (Step 11) + public-demo safeguards (Step 13).

POST /api/query {"question": "..."} -> RAGAnswer JSON (answer + citations).
GET  /api/quota                      -> this client's remaining query quota (never consumes).
GET  /api/corpus                     -> the public list of indexed documents.

The endpoints only translate between HTTP and the pipeline; every failure
becomes a short, safe message (no stack trace, key or provider body).

Quota semantics for POST /api/query (Step 13):
1. Body/question validation runs FIRST: an invalid request (empty, > 1000
   characters, malformed JSON) is rejected with 422 and consumes NO quota.
2. A valid request is then counted against the client's quota BEFORE any
   embedding / Pinecone / reranker / Gemini call; over quota -> 429, no cost.
3. Once counted, the request stays counted even if retrieval or generation
   fails later: expensive work may already have happened (abuse/cost protection).
4. If the corpus or the vector store is unusable, the request is refused with 503
   before step 2, so a broken setup never costs a visitor a query (Step 15A.1).
"""

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

# APIRouter: a group of routes that main.py attaches to the app.
# Depends: FastAPI "dependency injection" (FastAPI calls the given function
# and passes its result in; tests can swap it via app.dependency_overrides).
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.core.readiness import NotReadyError, ensure_ready
from app.embeddings.openrouter import EmbeddingError
from app.generation.llm import GenerationError
from app.generation.models import QueryRequest, RAGAnswer
from app.generation.pipeline import answer_question, validate_question
from app.ingestion.corpus_manifest import CorpusError
from app.ingestion.structured_chunker import DOCUMENT_TITLES
from app.retrieval.dense import RetrievalError
from app.retrieval.reranker import RerankError
from app.security.client_ip import ClientIdentityError, resolve_client_ip
from app.security.rate_limit import RateLimiter, RateLimitResult, RateLimitStoreError, get_rate_limiter
from app.vectorstore.pinecone_store import VectorStoreError

logger = logging.getLogger(__name__)

# prefix="/api": every route below starts with /api.
router = APIRouter(prefix="/api", tags=["query"])

# Generation failure kind -> (HTTP status, message shown to the client).
# 502 = the upstream service misbehaved, 503 = unavailable now, 504 = timed out.
GENERATION_ERRORS: dict[str, tuple[int, str]] = {
    "timeout": (504, "The answer generation service timed out. Please try again."),
    "rate_limited": (503, "The answer generation service is busy (rate limited). Please try again later."),
    "unavailable": (503, "The answer generation model is currently unavailable."),
    "provider_error": (502, "The answer generation service returned an error."),
    "invalid_response": (502, "The answer generation service returned an invalid response."),
}

# Errors of the retrieval stage (embedding, Pinecone, reranker, missing PDFs for BM25).
RETRIEVAL_ERRORS = (EmbeddingError, VectorStoreError, RetrievalError, RerankError, CorpusError, FileNotFoundError)

QUOTA_MESSAGE = ("The public research demo allows {limit} queries per rolling 24 hours per client. "
                 "This limit protects the demo from abuse. Please try again later.")

BUDGET_MESSAGE = ("The public research demo has reached its overall query budget for now. "
                  "Please try again later.")

# The quota store or the client identity failed; the reason goes to the server log only.
UNAVAILABLE_MESSAGE = "The service is temporarily unavailable. Please try again later."

AnswerFn = Callable[[str], RAGAnswer]


def get_answer_fn() -> AnswerFn:
    """Dependency: the function that answers questions (tests override it).

    FastAPI resolves dependencies BEFORE the route body runs. Checking readiness
    here therefore happens before quota is consumed and before any paid call.
    """
    try:
        ensure_ready()
    except NotReadyError as exc:
        # The reason goes to the server log only; visitors get a generic message.
        logger.error("Not ready to answer questions: %s", exc)
        raise HTTPException(status_code=503, detail="Document retrieval is currently unavailable.") from exc
    return answer_question


def rate_limit_headers(result: RateLimitResult) -> dict[str, str]:
    """Quota headers sent with every query response (IETF RateLimit header style).

    RateLimit-Reset is a number of SECONDS from now (not a date), as in the
    IETF draft; Retry-After (standard HTTP) is added only to 429 responses.
    """
    return {
        "RateLimit-Limit": str(result.limit),
        "RateLimit-Remaining": str(result.remaining),
        "RateLimit-Reset": str(result.reset_after_s),
        "RateLimit-Policy": f"{result.limit};w={settings.rate_limit_window_seconds}",
    }


def _reset_at(result: RateLimitResult) -> str | None:
    """ISO-8601 UTC time when the next quota slot frees up (None if nothing is counted)."""
    if result.reset_after_s <= 0:
        return None
    moment = datetime.now(timezone.utc) + timedelta(seconds=result.reset_after_s)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _quota_unavailable(exc: RateLimitStoreError) -> HTTPException:
    """Fail CLOSED: without a working quota store no paid request is run."""
    logger.error("Rate-limit store failed: %s", exc)
    return HTTPException(status_code=503, detail=UNAVAILABLE_MESSAGE)


def _client_id(request: Request) -> str:
    """Whose quota this request belongs to. Both routes use it, so they always agree.

    Fail CLOSED (Step 15D.1): without a reliable identity nothing is counted and no paid
    work runs. 503, not 400: the visitor did nothing wrong and cannot fix it, our hosting
    setup is at fault. No quota headers are sent, because no attempt was counted.
    """
    try:
        return resolve_client_ip(request, settings.trusted_proxy_hops, settings.client_ip_header)
    except ClientIdentityError as exc:
        logger.error("Client identity unavailable: %s", exc)
        raise HTTPException(status_code=503, detail=UNAVAILABLE_MESSAGE) from exc


# response_model: FastAPI documents the JSON shape on /docs.
@router.post("/query", response_model=RAGAnswer)
def query(
    body: QueryRequest,
    request: Request,
    answer_fn: AnswerFn = Depends(get_answer_fn),
    limiter: RateLimiter = Depends(get_rate_limiter),
):
    """Answer a cybersecurity question from the indexed NIST/CISA documents."""
    # A plain `def` (not async): FastAPI runs it in a worker thread, so the
    # blocking HTTP calls inside don't freeze the server.
    try:
        question = validate_question(body.question)
    except ValueError as exc:
        # 422 Unprocessable Entity: well-formed JSON but invalid. NO quota consumed.
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Count this accepted request BEFORE any paid work (embedding, Pinecone, Gemini).
    client_id = _client_id(request)
    try:
        quota = limiter.consume(client_id)
    except RateLimitStoreError as exc:
        raise _quota_unavailable(exc) from exc
    headers = rate_limit_headers(quota)

    if quota.budget_exhausted:
        # Step 14: the demo's GLOBAL budget (all clients together, rolling
        # window) is used up. 503 = "the service is unavailable", not "you did
        # something wrong"; the client's own quota is reported unchanged.
        retry_after = max(1, quota.reset_after_s)
        return JSONResponse(
            status_code=503,
            headers={**headers, "Retry-After": str(retry_after)},
            content={
                "error": "budget_exhausted",
                "message": BUDGET_MESSAGE,
                "retry_after_seconds": retry_after,
                "reset_at": _reset_at(quota),
            },
        )

    if not quota.allowed:
        # 429 Too Many Requests, with a structured body the frontend can show.
        # The client's IP is deliberately NOT echoed back or logged here.
        retry_after = max(1, quota.reset_after_s)
        return JSONResponse(
            status_code=429,
            headers={**headers, "Retry-After": str(retry_after)},
            content={
                "error": "rate_limited",
                "message": QUOTA_MESSAGE.format(limit=quota.limit),
                "limit": quota.limit,
                "remaining": 0,
                "retry_after_seconds": retry_after,
                "reset_at": _reset_at(quota),
            },
        )

    try:
        answer = answer_fn(question)
    except GenerationError as exc:
        status, message = GENERATION_ERRORS.get(exc.kind, (502, "Answer generation failed."))
        # The full (key-free) reason goes to the server log only.
        logger.error("Generation failed (%s): %s", exc.kind, exc)
        # headers=: the quota stays consumed, so the client still learns what is left.
        raise HTTPException(status_code=status, detail=message, headers=headers) from exc
    except RETRIEVAL_ERRORS as exc:
        logger.error("Retrieval failed (%s): %s", type(exc).__name__, exc)
        raise HTTPException(status_code=503, detail="Document retrieval is currently unavailable.",
                            headers=headers) from exc
    except Exception as exc:  # noqa: BLE001 - last line of defence: never leak a stack trace
        logger.exception("Unexpected error while answering a question")
        raise HTTPException(status_code=500, detail="Internal error while answering the question.",
                            headers=headers) from exc

    # model_dump(mode="json") turns the Pydantic answer into plain JSON data;
    # a JSONResponse lets us attach the quota headers.
    return JSONResponse(content=answer.model_dump(mode="json"), headers=headers)


@router.get("/quota")
def quota(request: Request, limiter: RateLimiter = Depends(get_rate_limiter)) -> JSONResponse:
    """This client's quota right now. Reading it never consumes a query."""
    try:
        result = limiter.status(_client_id(request))
    except RateLimitStoreError as exc:
        raise _quota_unavailable(exc) from exc
    return JSONResponse(
        headers=rate_limit_headers(result),
        content={
            "limit": result.limit,
            "remaining": result.remaining,
            "window_seconds": settings.rate_limit_window_seconds,
            # Seconds until the oldest counted query stops counting (0 = none counted).
            "reset_after_seconds": result.reset_after_s,
            "reset_at": _reset_at(result),
        },
    )


@router.get("/corpus")
def corpus() -> dict:
    """The indexed documents, as intentionally public metadata only.

    Title, publisher and the PDF filename shown in citations. No file system
    paths, vector IDs, namespaces or infrastructure details.
    """
    documents = [
        {
            # Path(...).stem: "nist-sp-800-53-r5.pdf" -> "nist-sp-800-53-r5".
            "id": Path(filename).stem,
            "title": title,
            "publisher": "CISA" if filename.startswith("cisa") else "NIST",
            "file": filename,
        }
        for filename, title in DOCUMENT_TITLES.items()
    ]
    return {"documents": documents, "count": len(documents)}
