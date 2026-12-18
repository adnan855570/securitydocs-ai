"""Tests for app.embeddings.openrouter.

NO test here calls the real OpenRouter API (which costs money and needs a
network). Instead we pass an httpx.Client built on httpx.MockTransport: a
fake transport that hands every request to our own Python function and
returns whatever response we construct. The code under test can't tell the
difference, but nothing ever leaves the machine.
"""

# json: decode the request body our code sent to the fake server.
import json
from collections.abc import Callable

import httpx
import pytest
from pydantic import SecretStr

from app.core.config import settings
from app.embeddings.openrouter import EmbeddingError, embed_chunks, embed_text, embed_texts
from app.models.document import DocumentChunk, DocumentChunkMetadata

FAKE_KEY = "sk-test-not-a-real-key"


# autouse=True: pytest runs this fixture before every test automatically.
@pytest.fixture(autouse=True)
def fake_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    # Use a fake key for every test, regardless of what is in backend/.env.
    # monkeypatch restores the real value after each test.
    monkeypatch.setattr(settings, "openrouter_api_key", SecretStr(FAKE_KEY))


def _mock_client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    """Build a real httpx.Client whose requests go to `handler`, not the network."""
    # MockTransport replaces the network layer: every request calls handler().
    return httpx.Client(transport=httpx.MockTransport(handler))


def _success_handler(request: httpx.Request) -> httpx.Response:
    """Pretend to be OpenRouter: return a 3-number vector per input text.

    Vector for input i is [i, i, i], so tests can see which vector came from
    which text. Items are returned in REVERSE order to prove the client sorts
    by "index" instead of trusting the response order.
    """
    # request.content = raw JSON bytes our client sent; read its "input" texts.
    inputs = json.loads(request.content)["input"]
    data = [{"index": i, "embedding": [float(i)] * 3} for i in range(len(inputs))]
    return httpx.Response(200, json={"data": list(reversed(data)), "usage": {"prompt_tokens": 5}})


# --- Input validation -------------------------------------------------------

def test_empty_text_is_rejected() -> None:
    # pytest.raises: the test passes only if the block raises ValueError.
    with pytest.raises(ValueError):
        embed_text("   ", http_client=_mock_client(_success_handler))


def test_empty_list_is_rejected() -> None:
    with pytest.raises(ValueError):
        embed_texts([], http_client=_mock_client(_success_handler))


def test_missing_api_key_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "openrouter_api_key", None)

    # match= also checks the error message (a regular-expression search).
    with pytest.raises(EmbeddingError, match="OPENROUTER_API_KEY is not set"):
        embed_text("hello", http_client=_mock_client(_success_handler))


# --- Successful responses ---------------------------------------------------

def test_valid_response_is_parsed() -> None:
    assert embed_text("MFA guidance", http_client=_mock_client(_success_handler)) == [0.0, 0.0, 0.0]


def test_request_sends_model_input_and_auth_header() -> None:
    # The fake server stores what it received so we can inspect the request.
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        captured["auth"] = request.headers["Authorization"]
        return _success_handler(request)

    embed_texts(["a", "b"], http_client=_mock_client(handler))

    assert captured["body"] == {"model": settings.embedding_model, "input": ["a", "b"]}
    assert captured["auth"] == f"Bearer {FAKE_KEY}"


def test_batch_order_is_preserved() -> None:
    vectors = embed_texts(["first", "second", "third"], http_client=_mock_client(_success_handler))

    # Response came back reversed, but vector i must still belong to text i.
    assert vectors == [[0.0] * 3, [1.0] * 3, [2.0] * 3]


def test_large_input_is_split_into_batches_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    # Shrink the batch size (by its import path) so 5 texts need 3 requests.
    monkeypatch.setattr("app.embeddings.openrouter.MAX_BATCH_SIZE", 2)
    batch_sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        batch_sizes.append(len(json.loads(request.content)["input"]))
        return _success_handler(request)

    vectors = embed_texts(["t0", "t1", "t2", "t3", "t4"], http_client=_mock_client(handler))

    assert batch_sizes == [2, 2, 1]  # 5 texts, max 2 per request
    assert len(vectors) == 5
    # Index restarts per batch in our fake, so values go 0,1 | 0,1 | 0.
    assert [v[0] for v in vectors] == [0.0, 1.0, 0.0, 1.0, 0.0]


def test_embed_chunks_pairs_vectors_with_metadata() -> None:
    chunks = [
        DocumentChunk(
            text=f"chunk {i}",
            metadata=DocumentChunkMetadata(source="x.pdf", page_number=4, chunk_index=i),
        )
        for i in range(2)
    ]

    embedded = embed_chunks(chunks, http_client=_mock_client(_success_handler))

    assert [e.metadata.chunk_index for e in embedded] == [0, 1]
    assert embedded[1].embedding == [1.0, 1.0, 1.0]
    assert embedded[1].metadata.source == "x.pdf"


# --- Error handling ---------------------------------------------------------

def test_http_error_status_becomes_embedding_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "Invalid API key"}})

    # "as error" keeps the raised exception so we can inspect its message.
    with pytest.raises(EmbeddingError, match="HTTP 401: Invalid API key") as error:
        embed_text("hello", http_client=_mock_client(handler))

    assert FAKE_KEY not in str(error.value)  # secrets never appear in errors


def test_network_failure_becomes_embedding_error() -> None:
    # Simulate the network failing instead of returning a response.
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out", request=request)

    with pytest.raises(EmbeddingError, match="Could not reach OpenRouter") as error:
        embed_text("hello", http_client=_mock_client(handler))

    assert FAKE_KEY not in str(error.value)


def test_error_inside_200_response_is_detected() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"error": {"message": "Model not found"}})

    with pytest.raises(EmbeddingError, match="Model not found"):
        embed_text("hello", http_client=_mock_client(handler))


# parametrize: run this test once for each bad response body below.
@pytest.mark.parametrize(
    "bad_body",
    [
        {},                                                 # no "data" at all
        {"data": []},                                       # zero embeddings for one input
        {"data": [{"index": 0}]},                           # item without "embedding"
        {"data": [{"index": 0, "embedding": []}]},          # empty vector
        {"data": [{"index": 5, "embedding": [1.0]}]},       # index doesn't match input
    ],
)
def test_missing_or_invalid_embeddings_are_rejected(bad_body: dict) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=bad_body)

    with pytest.raises(EmbeddingError):
        embed_text("hello", http_client=_mock_client(handler))


def test_non_json_response_is_rejected() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>Bad gateway</html>")

    with pytest.raises(EmbeddingError, match="not JSON"):
        embed_text("hello", http_client=_mock_client(handler))
