"""Tests for the Step 13 public-demo quota (5 accepted queries / rolling 24 h / client IP).

Store-level tests run against BOTH stores: the in-memory one and the Redis one
(on fakeredis, an in-process Redis imitation that also runs Lua scripts), so
the production atomic script is exercised without any Redis server or network.
API tests use FastAPI's TestClient with a fake answer function: no retrieval,
no LLM, no cost.
"""

import threading
from concurrent.futures import ThreadPoolExecutor

import fakeredis
import pytest
from fastapi.testclient import TestClient

from app.api.routes import get_answer_fn
from app.core.config import settings
from app.generation.llm import GenerationError
from app.generation.models import Latency, RAGAnswer, SourceReference, TokenUsage
from app.main import app
from app.security import rate_limit
from app.security.rate_limit import (
    InMemoryRateLimitStore,
    RateLimiter,
    RateLimitStoreError,
    RedisRateLimitStore,
    get_rate_limiter,
)

DAY = 86_400
CLIENT = ("203.0.113.7", 50000)        # TEST-NET-3 documentation addresses, never real users
OTHER_CLIENT = ("198.51.100.9", 50000)


# --- Helpers ---------------------------------------------------------------------------

class FakeClock:
    """A clock the test moves by hand: `clock.now += DAY` jumps a day instantly."""

    def __init__(self, now: float = 1_800_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:   # calling the object returns the current fake time
        return self.now


# params=[...]: every test using this fixture runs once per store type.
@pytest.fixture(params=["memory", "redis"])
def store(request):
    if request.param == "memory":
        return InMemoryRateLimitStore()
    # FakeRedis keeps data in this process; Lua scripts run via the `lupa` package.
    return RedisRateLimitStore(fakeredis.FakeRedis())


def _answer(question: str) -> RAGAnswer:
    source = SourceReference(source_id=1, chunk_id="nist-sp-800-53-r5-p179-s0", document="nist-sp-800-53-r5.pdf",
                             document_title="NIST SP 800-53 Rev. 5 Security and Privacy Controls", page_number=179,
                             control_id="IR-4", rerank_rank=1, rerank_score=0.93)
    return RAGAnswer(question=question, answer="Implement an incident handling capability [1].", abstained=False,
                     citations=[source], retrieved_evidence=[source], generation_model="google/gemini-3.1-flash-lite",
                     retrieval_method="reranked", evidence_count=1, finish_reason="stop",
                     usage=TokenUsage(input_tokens=900, output_tokens=30, total_tokens=930),
                     latency=Latency(retrieval_ms=2000, generation_ms=900, total_ms=2900))


class CountingAnswer:
    """Fake answer function that counts calls (= how much paid work WOULD have run)."""

    def __init__(self, error: Exception | None = None) -> None:
        self.calls = 0
        self.questions: list[str] = []   # Step 14: what the pipeline would have received
        self.error = error
        self._lock = threading.Lock()   # counted from several threads in one test

    def __call__(self, question: str) -> RAGAnswer:
        with self._lock:
            self.calls += 1
            self.questions.append(question)
        if self.error:
            raise self.error
        return _answer(question)


@pytest.fixture
def answer_fn():
    fake = CountingAnswer()
    # dependency_overrides: FastAPI calls our fake instead of the real pipeline.
    app.dependency_overrides[get_answer_fn] = lambda: fake
    yield fake
    app.dependency_overrides.clear()


def _client(address=CLIENT) -> TestClient:
    """TestClient whose requests come from `address` (the TCP peer the API sees)."""
    return TestClient(app, client=address)


def _ask(client: TestClient, question: str = "What does IR-4 require?"):
    return client.post("/api/query", json={"question": question})


# --- Store semantics (both stores) -------------------------------------------------------

def test_five_hits_allowed_then_rejected(store) -> None:
    results = [store.hit("k", 5, DAY, now=1000.0 + i) for i in range(6)]

    assert [r.allowed for r in results] == [True] * 5 + [False]
    assert [r.remaining for r in results] == [4, 3, 2, 1, 0, 0]
    # The oldest counted hit (t=1000) frees its slot at t=1000+DAY; asked at t=1005.
    assert results[-1].reset_after_s == DAY - 5


def test_window_is_rolling_not_calendar(store) -> None:
    for i in range(5):
        store.hit("k", 5, DAY, now=1000.0 + i * 60)        # hits at +0, +60, ... +240 s
    assert not store.hit("k", 5, DAY, now=1000.0 + DAY - 1).allowed
    # Just after the FIRST hit expires exactly one slot is free again.
    assert store.hit("k", 5, DAY, now=1000.0 + DAY + 1).allowed
    assert not store.hit("k", 5, DAY, now=1000.0 + DAY + 2).allowed


def test_keys_are_isolated(store) -> None:
    for i in range(5):
        store.hit("a", 5, DAY, now=1000.0 + i)
    assert not store.hit("a", 5, DAY, now=1010.0).allowed
    assert store.hit("b", 5, DAY, now=1010.0).allowed


def test_peek_never_consumes(store) -> None:
    for _ in range(3):
        assert store.peek("k", 5, DAY, now=1000.0).remaining == 5
    store.hit("k", 5, DAY, now=1000.0)
    peeked = store.peek("k", 5, DAY, now=1001.0)
    assert (peeked.remaining, peeked.allowed, peeked.reset_after_s) == (4, True, DAY - 1)


def test_rejected_hits_do_not_extend_the_window(store) -> None:
    for i in range(5):
        store.hit("k", 5, DAY, now=1000.0 + i)
    for i in range(10):   # hammering while blocked must not push the reset further out
        store.hit("k", 5, DAY, now=2000.0 + i)
    assert store.hit("k", 5, DAY, now=1000.0 + DAY + 0.5).allowed


def test_concurrent_hits_cannot_exceed_the_limit(store) -> None:
    # 40 threads race for 5 slots; the check-and-record step is atomic, so
    # exactly 5 can win. A Barrier releases all threads at the same moment.
    barrier = threading.Barrier(40)

    def attempt(_: int) -> bool:
        barrier.wait()
        return store.hit("k", 5, DAY, now=1000.0).allowed

    with ThreadPoolExecutor(max_workers=40) as pool:
        outcomes = list(pool.map(attempt, range(40)))
    assert sum(outcomes) == 5


def test_redis_store_failure_raises_store_error() -> None:
    class BrokenClient:
        def register_script(self, script):
            def run(keys, args):
                raise ConnectionError("redis://user:secret@host:6379 refused")
            return run

    with pytest.raises(RateLimitStoreError) as info:
        RedisRateLimitStore(BrokenClient()).hit("k", 5, DAY, now=1.0)
    assert "secret" not in str(info.value)   # the URL (with password) is never echoed


def test_limiter_uses_injected_clock_and_can_be_disabled() -> None:
    clock = FakeClock()
    limiter = RateLimiter(InMemoryRateLimitStore(), limit=5, window_s=DAY, clock=clock)
    for _ in range(5):
        assert limiter.consume("ip").allowed
    assert not limiter.consume("ip").allowed
    clock.now += DAY + 1          # "travel" one day ahead: everything has expired
    assert limiter.consume("ip").remaining == 4

    disabled = RateLimiter(InMemoryRateLimitStore(), limit=5, window_s=DAY, enabled=False)
    assert all(disabled.consume("ip").allowed for _ in range(20))


def test_redis_store_requires_a_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "redis_url", None)
    with pytest.raises(RuntimeError, match="REDIS_URL"):
        rate_limit.build_store("redis")
    with pytest.raises(RuntimeError, match="Unknown"):
        rate_limit.build_store("sqlite")


# --- API: what consumes quota ---------------------------------------------------------------

def test_requests_one_to_five_succeed_and_six_is_429(answer_fn) -> None:
    with _client() as client:
        responses = [_ask(client) for _ in range(6)]

    assert [r.status_code for r in responses] == [200] * 5 + [429]
    assert [r.headers["RateLimit-Remaining"] for r in responses[:5]] == ["4", "3", "2", "1", "0"]
    blocked = responses[5]
    body = blocked.json()
    assert body["error"] == "rate_limited" and body["limit"] == 5 and body["remaining"] == 0
    assert 0 < body["retry_after_seconds"] <= DAY and body["reset_at"].endswith("Z")
    assert blocked.headers["Retry-After"] == str(body["retry_after_seconds"])
    assert blocked.headers["RateLimit-Limit"] == "5"
    assert "rolling 24 hours" in body["message"]
    # The 6th request never reached the (paid) pipeline.
    assert answer_fn.calls == 5


def test_429_does_not_leak_internals(answer_fn) -> None:
    with _client() as client:
        for _ in range(5):
            _ask(client)
        blocked = _ask(client)
    text = blocked.text.lower()
    assert CLIENT[0] not in text and "redis" not in text and "ratelimit:" not in text


def test_quota_is_isolated_between_client_ips(answer_fn) -> None:
    with _client(CLIENT) as first:
        for _ in range(5):
            _ask(first)
        assert _ask(first).status_code == 429
    with _client(OTHER_CLIENT) as second:
        assert _ask(second).status_code == 200


@pytest.mark.parametrize("payload", [
    {"question": ""},
    {"question": "   "},
    {"question": "x" * 1001},
    {},                          # missing field
    {"question": 42},            # wrong type
])
def test_invalid_requests_do_not_consume_quota(answer_fn, payload) -> None:
    with _client() as client:
        for _ in range(10):
            assert client.post("/api/query", json=payload).status_code == 422
        assert client.get("/api/quota").json()["remaining"] == 5
        assert _ask(client).status_code == 200
    assert answer_fn.calls == 1


def test_health_root_quota_corpus_and_preflight_do_not_consume(answer_fn) -> None:
    with _client() as client:
        for _ in range(10):
            client.get("/health")
            client.get("/")
            client.get("/api/quota")
            client.get("/api/corpus")
            client.options("/api/query", headers={"Origin": "http://localhost:3000",
                                                  "Access-Control-Request-Method": "POST"})
        assert client.get("/api/quota").json()["remaining"] == 5


def test_provider_failure_after_acceptance_still_counts() -> None:
    failing = CountingAnswer(error=GenerationError("upstream 500", "provider_error"))
    app.dependency_overrides[get_answer_fn] = lambda: failing
    try:
        with _client() as client:
            responses = [_ask(client) for _ in range(6)]
    finally:
        app.dependency_overrides.clear()
    # Documented semantics: accepted requests count even if generation then fails.
    assert [r.status_code for r in responses] == [502] * 5 + [429]
    assert responses[0].headers["RateLimit-Remaining"] == "4"
    assert failing.calls == 5


def test_quota_endpoint_reports_without_consuming(answer_fn) -> None:
    with _client() as client:
        fresh = client.get("/api/quota").json()
        _ask(client)
        after = client.get("/api/quota")
    assert fresh == {"limit": 5, "remaining": 5, "window_seconds": DAY, "reset_after_seconds": 0, "reset_at": None}
    assert after.json()["remaining"] == 4 and after.headers["RateLimit-Remaining"] == "4"
    assert 0 < after.json()["reset_after_seconds"] <= DAY


def test_spoofed_forwarded_for_is_ignored_without_trusted_proxy(answer_fn) -> None:
    # Default TRUSTED_PROXY_HOPS=0: a new fake IP per request must not reset the quota.
    with _client() as client:
        codes = [client.post("/api/query", json={"question": "q?"},
                             headers={"X-Forwarded-For": f"10.0.0.{i}"}).status_code for i in range(6)]
    assert codes == [200] * 5 + [429]


def test_concurrent_api_requests_cannot_bypass_the_limit(answer_fn) -> None:
    with _client() as client:
        barrier = threading.Barrier(12)

        def ask(_: int) -> int:
            barrier.wait()
            return _ask(client).status_code

        with ThreadPoolExecutor(max_workers=12) as pool:
            codes = list(pool.map(ask, range(12)))
    assert codes.count(200) == 5 and codes.count(429) == 7
    assert answer_fn.calls == 5


def test_store_failure_fails_closed(answer_fn) -> None:
    class DownStore:
        def hit(self, *args, **kwargs):
            raise RateLimitStoreError("Rate-limit store unavailable (ConnectionError)")

        peek = hit

    app.dependency_overrides[get_rate_limiter] = lambda: RateLimiter(DownStore(), 5, DAY)
    with _client() as client:
        response = _ask(client)
        quota = client.get("/api/quota")
    assert response.status_code == 503 and quota.status_code == 503
    assert "ConnectionError" not in response.text
    assert answer_fn.calls == 0   # no paid work without a working quota check


# --- CORS and corpus --------------------------------------------------------------------------

def test_cors_allows_only_configured_origins() -> None:
    with _client() as client:
        allowed = client.options("/api/query", headers={"Origin": "http://localhost:3000",
                                                        "Access-Control-Request-Method": "POST"})
        denied = client.options("/api/query", headers={"Origin": "https://evil.example",
                                                       "Access-Control-Request-Method": "POST"})
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert "access-control-allow-credentials" not in allowed.headers
    assert "access-control-allow-origin" not in denied.headers


def test_cors_exposes_rate_limit_headers(answer_fn) -> None:
    with _client() as client:
        response = client.post("/api/query", json={"question": "q?"}, headers={"Origin": "http://localhost:3000"})
    exposed = response.headers["access-control-expose-headers"]
    assert "RateLimit-Remaining" in exposed and "Retry-After" in exposed


def test_corpus_exposes_only_public_metadata() -> None:
    with _client() as client:
        body = client.get("/api/corpus").json()
    assert body["count"] == 5
    for document in body["documents"]:
        assert set(document) == {"id", "title", "publisher", "file"}
        assert "/" not in document["file"] and "\\" not in document["file"]
        assert document["publisher"] in {"NIST", "CISA"}
    assert {d["publisher"] for d in body["documents"]} == {"NIST", "CISA"}
