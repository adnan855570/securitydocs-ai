"""Turn text into embedding vectors using OpenRouter's embeddings API.

An embedding is a list of numbers that represents the MEANING of a text.
Texts about similar topics get vectors that point in similar directions,
which is what lets us later find chunks relevant to a question.

OpenRouter exposes an OpenAI-compatible endpoint, so a plain HTTP POST with
httpx is enough; no SDK needed.
"""

# Standard logging: reports token usage/cost without print().
import logging
# lru_cache(maxsize=1) on a no-argument function = "create once, then reuse".
from functools import lru_cache

# Used to send HTTP requests to OpenRouter.
import httpx

# Loads application settings (API key, model name) from environment variables.
from app.core.config import settings
from app.models.document import DocumentChunk, EmbeddedChunk

logger = logging.getLogger(__name__)

OPENROUTER_EMBEDDINGS_URL = "https://openrouter.ai/api/v1/embeddings"

# Fail instead of hanging forever if OpenRouter or the network stalls.
REQUEST_TIMEOUT_SECONDS = 60.0

# How many texts are sent per HTTP request. One request per text would mean
# 3,246 round trips for the corpus; one giant request risks hitting provider
# size limits. 100 x ~1000-char chunks (~25k tokens) is comfortably safe.
MAX_BATCH_SIZE = 100


# Custom exception: callers can catch embedding failures specifically.
class EmbeddingError(Exception):
    """The embedding API could not be reached or returned something unusable.

    Messages never include the API key or the request headers.
    """


@lru_cache(maxsize=1)
def get_shared_http_client() -> httpx.Client:
    """One pooled HTTP client per process for all OpenRouter calls (Step 13).

    A new httpx.Client per request pays a fresh TCP + TLS handshake every time
    (~0.5-1 s to openrouter.ai). A shared client keeps connections open and
    reuses them. httpx.Client is safe to use from several threads at once.
    It only changes HOW we connect: request bodies are exactly the same.
    """
    return httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS)


def embed_text(text: str, http_client: httpx.Client | None = None) -> list[float]:
    """Embed a single text (e.g. a user's query)."""
    # Reuse the batch function with a one-item list; [0] takes its only vector.
    return embed_texts([text], http_client=http_client)[0]


def embed_texts(texts: list[str], http_client: httpx.Client | None = None) -> list[list[float]]:
    """Embed many texts, returning vectors in the SAME order as the input.

    http_client is optional: tests pass a fake one so no real (paid) request
    is ever made. In normal use the shared pooled client is used (and kept open).
    """
    # Validate before spending money on an API call.
    _validate_texts(texts)
    api_key = _get_api_key()

    # "a or b" = use the caller's client if given, otherwise the shared one.
    client = http_client or get_shared_http_client()
    embeddings: list[list[float]] = []
    # range(0, n, step) gives batch start positions: 0, 100, 200, ...
    for start in range(0, len(texts), MAX_BATCH_SIZE):
        # Slice [start : start + size] takes one batch of texts.
        batch = texts[start : start + MAX_BATCH_SIZE]
        # Batches are processed in order and appended in order, so the
        # overall result lines up with the input list.
        embeddings.extend(_embed_batch(client, batch, api_key))
    return embeddings


def embed_chunks(
    chunks: list[DocumentChunk], http_client: httpx.Client | None = None
) -> list[EmbeddedChunk]:
    """Embed chunk texts and pair each vector with its chunk's text + metadata."""
    # Only the texts are sent to the API; metadata stays local.
    vectors = embed_texts([chunk.text for chunk in chunks], http_client=http_client)
    # zip relies on embed_texts preserving order: vector i belongs to chunk i.
    # strict=True raises if the two lists ever have different lengths.
    return [
        EmbeddedChunk(text=chunk.text, metadata=chunk.metadata, embedding=vector)
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]


def _validate_texts(texts: list[str]) -> None:
    """Reject an empty list or blank texts before any API call."""
    # Embedding an empty string wastes a request and yields a meaningless vector.
    if not texts:
        raise ValueError("texts must contain at least one string")
    for position, text in enumerate(texts):
        if not text.strip():
            raise ValueError(f"Text at position {position} is empty or whitespace-only")


def _get_api_key() -> str:
    """Return the OpenRouter key, or fail clearly if it isn't configured."""
    if settings.openrouter_api_key is None:
        raise EmbeddingError("OPENROUTER_API_KEY is not set. Add it to backend/.env.")
    # Unwrap the SecretStr only at the moment the key is actually needed.
    return settings.openrouter_api_key.get_secret_value()


def _embed_batch(client: httpx.Client, batch: list[str], api_key: str) -> list[list[float]]:
    """Send one request for up to MAX_BATCH_SIZE texts and validate the reply."""
    try:
        response = client.post(
            OPENROUTER_EMBEDDINGS_URL,
            # Bearer token authentication: how OpenRouter identifies our account.
            headers={"Authorization": f"Bearer {api_key}"},
            # Request body: model = which embedding model; input = texts to embed.
            json={"model": settings.embedding_model, "input": batch},
        )
    except httpx.HTTPError as exc:
        # Timeouts, DNS failures, refused connections... Only the error TYPE is
        # put in the message, never the request (which holds the auth header).
        raise EmbeddingError(f"Could not reach OpenRouter ({type(exc).__name__})") from exc

    # Any status other than 200 OK means the request failed (401, 402, 429, 500...).
    if response.status_code != 200:
        raise EmbeddingError(
            f"OpenRouter returned HTTP {response.status_code}: {_error_detail(response)}"
        )

    try:
        # Parse the JSON body into Python dicts/lists.
        body = response.json()
    except ValueError as exc:
        raise EmbeddingError("OpenRouter returned a response that is not JSON") from exc

    # OpenRouter can report some failures inside a 200 response.
    if "error" in body:
        raise EmbeddingError(f"OpenRouter returned an error: {_error_detail(response)}")

    _log_usage(body, len(batch))
    return _parse_embeddings(body, expected_count=len(batch))


def _parse_embeddings(body: dict, expected_count: int) -> list[list[float]]:
    """Check the reply really contains one usable vector per input text."""
    # Expected shape: {"data": [{"index": 0, "embedding": [...]}, ...]}
    data = body.get("data")
    if not isinstance(data, list) or len(data) != expected_count:
        # Conditional expression: "a if condition else b".
        got = len(data) if isinstance(data, list) else "none"
        raise EmbeddingError(f"Expected {expected_count} embeddings, got {got}")

    # Each item carries an "index" saying which input it belongs to. Sorting by
    # it guarantees order even if the API ever returns items shuffled.
    # key=lambda ... tells sorted() which value to sort by.
    items = sorted(data, key=lambda item: item.get("index", -1))
    if [item.get("index") for item in items] != list(range(expected_count)):
        raise EmbeddingError("Embedding indexes in the response don't match the inputs")

    embeddings: list[list[float]] = []
    for item in items:
        vector = item.get("embedding")
        if not isinstance(vector, list) or not vector:
            raise EmbeddingError(f"Missing or empty embedding at index {item['index']}")
        # float() guarantees every value is a real float, not e.g. an int.
        embeddings.append([float(value) for value in vector])

    # All vectors from one model must have the same length (the "dimension").
    # A set keeps unique values, so one distinct length -> set of size 1.
    if len({len(vector) for vector in embeddings}) != 1:
        raise EmbeddingError("Embeddings in one response have different dimensions")
    return embeddings


def _error_detail(response: httpx.Response) -> str:
    """Pull a short, human-readable message out of an error response."""
    try:
        message = response.json().get("error", {}).get("message")
    except (ValueError, AttributeError):
        # Body wasn't JSON, or "error" wasn't a dict.
        message = None
    text = str(message or response.text or "no details")
    # Step 14: the provider's error text ends up in server logs, so redact our
    # key if a provider ever echoed it back, and flatten line breaks so a
    # crafted body cannot forge extra log lines. Redact BEFORE truncating.
    if settings.openrouter_api_key is not None:
        text = text.replace(settings.openrouter_api_key.get_secret_value(), "***")
    text = text.replace("\r", " ").replace("\n", " ")
    # Truncate: error bodies can be long HTML pages.
    return text[:300]


def _log_usage(body: dict, text_count: int) -> None:
    """Log tokens used and cost reported by OpenRouter (INFO level)."""
    # "or {}" covers both a missing and a null "usage" field.
    usage = body.get("usage") or {}
    logger.info(
        "Embedded %d texts with %s (prompt_tokens=%s, cost=%s)",
        text_count,
        settings.embedding_model,
        usage.get("prompt_tokens", "?"),
        usage.get("cost", "?"),
    )
