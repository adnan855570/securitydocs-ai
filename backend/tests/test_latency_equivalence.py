"""Step 13 latency optimisations change HOW we connect, never WHAT we send.

Offline proof (no network): with the new shared/cached connections the
embedding request, the Pinecone search arguments and the LLM request are
identical to those made with explicitly supplied clients (the Step 11/12 path).
Rankings were additionally checked online once against the frozen Step 12
results (scripts/retrieval_regression.py: 30/30 identical).
"""

import json
from types import SimpleNamespace

import httpx
import pytest
# Document: the SDK's match object (as in tests/test_dense_retrieval.py).
from pinecone import Document
from pydantic import SecretStr

from app.core import warmup
from app.core.config import settings
from app.embeddings import openrouter
from app.generation import llm
from app.retrieval import dense
from app.vectorstore import pinecone_store

DIMENSION = 4


@pytest.fixture(autouse=True)
def fake_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    # Fake key and tiny vectors for every test; monkeypatch restores them afterwards.
    monkeypatch.setattr(settings, "openrouter_api_key", SecretStr("sk-test-not-a-real-key"))
    monkeypatch.setattr(settings, "embedding_dimension", DIMENSION)


class Recorder:
    """An httpx.Client on a MockTransport that remembers every request body."""

    def __init__(self, reply: dict) -> None:
        self.bodies: list[dict] = []
        self.reply = reply
        self.client = httpx.Client(transport=httpx.MockTransport(self._handle))

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        return httpx.Response(200, json=self.reply)


EMBED_REPLY = {"data": [{"index": 0, "embedding": [0.1] * DIMENSION}], "usage": {"prompt_tokens": 3}}
CHAT_REPLY = {"model": "google/gemini-3.1-flash-lite-20260507",
              "choices": [{"message": {"content": "Answer [1]."}, "finish_reason": "stop"}],
              "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13, "cost": 0.0001}}


def test_shared_embedding_client_sends_the_same_request(monkeypatch: pytest.MonkeyPatch) -> None:
    explicit, shared = Recorder(EMBED_REPLY), Recorder(EMBED_REPLY)
    # Replace the process-wide client factory with one returning our recorder.
    monkeypatch.setattr(openrouter, "get_shared_http_client", lambda: shared.client)

    with_client = openrouter.embed_text("What does IR-4 require?", http_client=explicit.client)
    without = openrouter.embed_text("What does IR-4 require?")

    assert without == with_client
    assert shared.bodies == explicit.bodies          # identical JSON payloads
    assert shared.client.is_closed is False          # the shared pool is kept open


def test_shared_client_is_created_once_per_process() -> None:
    openrouter.get_shared_http_client.cache_clear()
    try:
        assert openrouter.get_shared_http_client() is openrouter.get_shared_http_client()
    finally:
        openrouter.get_shared_http_client().close()
        openrouter.get_shared_http_client.cache_clear()


def test_llm_with_shared_client_sends_the_same_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    explicit, shared = Recorder(CHAT_REPLY), Recorder(CHAT_REPLY)
    monkeypatch.setattr(llm, "get_shared_http_client", lambda: shared.client)

    a = llm.OpenRouterLLMProvider(http_client=explicit.client).generate("system", "user")
    b = llm.OpenRouterLLMProvider().generate("system", "user")

    assert a == b
    assert shared.bodies == explicit.bodies and len(shared.bodies) == 1   # still exactly one request
    assert shared.bodies[0]["temperature"] == 0.0 and shared.bodies[0]["max_tokens"] == 600
    assert shared.bodies[0]["reasoning"] == {"effort": "none"}
    assert llm.GENERATION_TIMEOUT_SECONDS == 60.0


class FakeIndex:
    """Records Pinecone search arguments; returns one fixed match."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self._match = Document({"_id": "nist-sp-800-53-r5-p179-s0", "_score": 0.9, "text": "IR-4 ...",
                                "source": "nist-sp-800-53-r5.pdf", "page_number": 179.0, "document_type": "pdf",
                                "chunk_index": 0.0})
        # The real SDK exposes search as index.documents.search(...).
        self.documents = SimpleNamespace(search=self._search)

    def _search(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(matches=[self._match])


def test_cached_index_gets_the_same_search_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dense, "embed_text", lambda text: [0.1] * DIMENSION)
    explicit, cached = FakeIndex(), FakeIndex()
    monkeypatch.setattr(dense, "get_default_index", lambda: cached)

    a = dense.retrieve("q?", top_k=20, index=explicit, namespace="structured-v1")
    b = dense.retrieve("q?", top_k=20, namespace="structured-v1")

    assert a == b
    assert cached.calls == explicit.calls   # same namespace, vector, top_k, fields


def test_default_index_connects_and_validates_only_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"client": 0, "ensure": 0}

    def fake_client():
        calls["client"] += 1
        return "client"

    def fake_ensure(client):
        calls["ensure"] += 1
        return f"index-from-{client}"

    monkeypatch.setattr(pinecone_store, "get_pinecone_client", fake_client)
    # Step 15A.1: the runtime path connects with connect_index, which never creates.
    monkeypatch.setattr(pinecone_store, "connect_index", fake_ensure)
    pinecone_store.get_default_index.cache_clear()
    try:
        first, second = pinecone_store.get_default_index(), pinecone_store.get_default_index()
    finally:
        pinecone_store.get_default_index.cache_clear()
    assert first is second
    assert first == "index-from-client"
    assert calls == {"client": 1, "ensure": 1}


def test_warm_up_times_each_step_and_survives_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken():
        raise ConnectionError("pinecone down")

    monkeypatch.setattr(warmup, "WARMUP_STEPS", (("ok_step", lambda: None), ("broken_step", broken)))
    timings = warmup.warm_up()

    assert isinstance(timings["ok_step"], float)
    assert timings["broken_step"] == "failed: ConnectionError"   # logged, not raised
    assert "total" in timings
