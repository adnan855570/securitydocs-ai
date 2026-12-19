"""Step 14 security regression tests (offline; fakes only, no paid calls).

One section per finding fixed in the Step 14 audit
(docs/security/STEP14_SECURITY_AUDIT.md):

F-01 cross-site POST without preflight      F-02 request body size cap
F-03 global (all-client) query budget       F-05 settings validation + production guard
F-06 backend security headers               F-08 multi-line X-Forwarded-For
F-09 422 responses do not echo input        F-10 in-memory store sweep
F-12 malformed Redis reply fails closed     F-13 secret redaction in log text
plus abuse inputs and API docs exposure.
"""

import asyncio
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fakeredis
import httpx
import pytest
from pydantic import SecretStr, ValidationError
from starlette.requests import Request

from app.core.config import Settings, settings
from app.embeddings.openrouter import _error_detail
from app.main import app
from app.security import rate_limit
from app.security.client_ip import resolve_client_ip
from app.security.headers import SecurityHeadersMiddleware
from app.security.rate_limit import (
    GLOBAL_KEY,
    KEY_PREFIX,
    InMemoryRateLimitStore,
    RateLimiter,
    RateLimitStoreError,
    RedisRateLimitStore,
    get_rate_limiter,
)
from app.security.request_limits import MAX_BODY_BYTES, RequestGuardMiddleware
from app.vectorstore.pinecone_store import _safe_message
# Shared fakes from the Step 13 rate-limit tests. `answer_fn` is a pytest
# fixture: importing it makes it available to the tests in this module.
from tests.test_rate_limit import DAY, FakeClock, _client, answer_fn  # noqa: F401

ALLOWED_ORIGIN = "http://localhost:3000"
BACKEND_DIR = Path(__file__).resolve().parents[1]


def _remaining(client) -> int:
    return client.get("/api/quota").json()["remaining"]


# --- F-01: cross-site requests cannot trigger paid work ---------------------------------

@pytest.mark.parametrize("headers", [
    {},                                                    # fetch(..., {body: new Blob([...])}): no Content-Type
    {"Content-Type": "text/plain"},                        # classic "simple request" type
    {"Content-Type": "application/x-www-form-urlencoded"},
    {"Content-Type": "multipart/form-data; boundary=x"},
])
def test_post_without_json_content_type_is_415_and_costs_nothing(answer_fn, headers) -> None:
    client = _client()
    response = client.post("/api/query", content=b'{"question": "What does IR-4 require?"}', headers=headers)
    assert response.status_code == 415
    assert answer_fn.calls == 0                 # no paid pipeline
    assert _remaining(client) == 5              # no quota consumed


@pytest.mark.parametrize("origin", ["https://evil.example", "null", "http://localhost:3000.evil.example",
                                    "http://LOCALHOST:3000", "http://localhost:3001"])
def test_post_from_a_foreign_origin_is_403(answer_fn, origin) -> None:
    client = _client()
    response = client.post("/api/query", json={"question": "What does IR-4 require?"}, headers={"Origin": origin})
    assert response.status_code == 403
    assert answer_fn.calls == 0
    assert _remaining(client) == 5


def test_post_from_the_allowed_origin_and_without_origin_still_works(answer_fn) -> None:
    client = _client()
    assert client.post("/api/query", json={"question": "Q1"}, headers={"Origin": ALLOWED_ORIGIN}).status_code == 200
    # No Origin header = not a browser cross-site request (curl, scripts): normal rules apply.
    assert client.post("/api/query", json={"question": "Q2"}).status_code == 200
    # A charset parameter is fine.
    response = client.post("/api/query", content=b'{"question": "Q3"}',
                           headers={"Content-Type": "application/json; charset=utf-8"})
    assert response.status_code == 200
    assert answer_fn.calls == 3


def test_same_origin_post_is_allowed_for_the_api_docs_page(answer_fn) -> None:
    """Swagger's "Try it out" on /docs posts with Origin = the API's own origin."""
    response = _client().post("/api/query", json={"question": "Q"}, headers={"Origin": "http://testserver"})
    assert response.status_code == 200


def test_unexpected_error_outside_the_route_is_a_json_500_with_security_headers(answer_fn) -> None:
    """Re-review R-2: even an unhandled error gets nosniff/CSP/CORS headers and no traceback."""
    def broken_limiter():
        raise RuntimeError("store misconfigured: redis://user:secret@host")

    app.dependency_overrides[get_rate_limiter] = broken_limiter
    response = _client().post("/api/query", json={"question": "Q"}, headers={"Origin": ALLOWED_ORIGIN})
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}
    assert "secret" not in response.text and "Traceback" not in response.text
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["access-control-allow-origin"] == ALLOWED_ORIGIN


def test_preflight_from_a_foreign_origin_gets_no_cors_permission() -> None:
    response = _client().options("/api/query", headers={"Origin": "https://evil.example",
                                                        "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in response.headers


# --- F-02: body size cap (both paths) -------------------------------------------------

def test_declared_content_length_over_the_cap_is_413_before_reading(answer_fn) -> None:
    client = _client()
    body = b'{"question": "' + b"a" * (5 * 1024 * 1024) + b'"}'      # ~5 MB, 320x the cap
    response = client.post("/api/query", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 413
    assert answer_fn.calls == 0
    assert _remaining(client) == 5


def test_streamed_body_without_content_length_is_413(answer_fn) -> None:
    client = _client()

    def chunks():
        # A generator body: httpx sends it with Transfer-Encoding: chunked (no length).
        yield b'{"question": "'
        for _ in range(128):
            yield b"a" * 8192                   # 1 MiB in total, 64x the cap
        yield b'"}'

    response = client.post("/api/query", content=chunks(), headers={"Content-Type": "application/json"})
    assert "content-length" not in response.request.headers
    assert response.status_code == 413
    assert answer_fn.calls == 0
    assert _remaining(client) == 5


def test_streaming_guard_stops_reading_at_the_cap() -> None:
    """ASGI-level proof: the guard stops pulling chunks once the cap is passed,
    so an endless upload is never buffered."""
    pulled = {"count": 0}

    async def endless_receive():
        pulled["count"] += 1
        return {"type": "http.request", "body": b"x" * 8192, "more_body": True}

    sent = []

    async def send(message):
        sent.append(message)

    async def app_reading_everything(scope, receive, send_):
        # Like FastAPI: keep reading until the body ends or the client disconnects.
        while True:
            message = await receive()
            if message["type"] == "http.disconnect" or not message.get("more_body"):
                break
        await send_({"type": "http.response.start", "status": 200, "headers": []})
        await send_({"type": "http.response.body", "body": b"ok"})

    guard = RequestGuardMiddleware(app_reading_everything, allowed_origins=[ALLOWED_ORIGIN])
    scope = {"type": "http", "method": "POST", "path": "/api/query",
             "headers": [(b"content-type", b"application/json")]}
    asyncio.run(guard(scope, endless_receive, send))
    # 16 KiB / 8 KiB chunks: rejected on the 3rd chunk, never more.
    assert pulled["count"] == MAX_BODY_BYTES // 8192 + 1
    assert sent[0]["status"] == 413
    assert len(sent) == 2                       # only our 413; the app's 200 was dropped


def test_invalid_content_length_is_400() -> None:
    sent = []

    async def send(message):
        sent.append(message)

    async def never_called(scope, receive, send_):
        raise AssertionError("app must not run")

    guard = RequestGuardMiddleware(never_called, allowed_origins=[ALLOWED_ORIGIN])
    scope = {"type": "http", "method": "POST", "path": "/api/query",
             "headers": [(b"content-length", b"12abc"), (b"content-type", b"application/json")]}
    asyncio.run(guard(scope, None, send))
    assert sent[0]["status"] == 400


# --- F-03: global budget (rolling window, atomic) -------------------------------------------

@pytest.fixture(params=["memory", "redis"])
def store(request):
    if request.param == "memory":
        return InMemoryRateLimitStore()
    return RedisRateLimitStore(fakeredis.FakeRedis())


def test_global_budget_caps_all_clients_together(store) -> None:
    clock = FakeClock()
    limiter = RateLimiter(store, 5, DAY, clock=clock, global_limit=3)
    assert [limiter.consume(f"10.0.0.{i}").allowed for i in range(1, 4)] == [True, True, True]
    refused = limiter.consume("10.0.0.4")
    assert not refused.allowed and refused.budget_exhausted
    # The refused client's OWN quota was not touched.
    assert limiter.status("10.0.0.4").remaining == 5
    assert refused.reset_after_s == DAY


def test_global_budget_is_a_rolling_window(store) -> None:
    clock = FakeClock()
    limiter = RateLimiter(store, 5, DAY, clock=clock, global_limit=2)
    limiter.consume("a")
    clock.now += 3600
    limiter.consume("b")
    assert limiter.consume("c").budget_exhausted
    clock.now += DAY - 3600 + 1                 # only the FIRST query has left the window
    assert limiter.consume("c").allowed
    assert limiter.consume("d").budget_exhausted


def test_a_client_over_its_own_limit_cannot_burn_the_global_budget(store) -> None:
    clock = FakeClock()
    limiter = RateLimiter(store, 5, DAY, clock=clock, global_limit=10)
    results = [limiter.consume("greedy") for _ in range(20)]
    assert sum(r.allowed for r in results) == 5
    assert not any(r.budget_exhausted for r in results)
    # Only the 5 accepted queries were counted globally.
    assert store.peek(GLOBAL_KEY, 10, DAY, clock.now).remaining == 5


def test_concurrent_clients_cannot_exceed_the_global_budget(store) -> None:
    limiter = RateLimiter(store, 5, DAY, global_limit=7)
    with ThreadPoolExecutor(max_workers=30) as pool:
        results = list(pool.map(limiter.consume, [f"10.1.0.{i}" for i in range(30)]))
    assert sum(r.allowed for r in results) == 7


def test_api_answers_503_budget_exhausted_without_paid_work(answer_fn) -> None:
    limiter = RateLimiter(InMemoryRateLimitStore(), 5, DAY, global_limit=1)
    app.dependency_overrides[get_rate_limiter] = lambda: limiter
    first = _client(("203.0.113.1", 1)).post("/api/query", json={"question": "Q"})
    second = _client(("203.0.113.2", 1)).post("/api/query", json={"question": "Q"})
    assert first.status_code == 200
    assert second.status_code == 503
    assert second.json()["error"] == "budget_exhausted"
    assert int(second.headers["Retry-After"]) > 0
    assert answer_fn.calls == 1                 # (the answer_fn fixture clears the overrides)


def test_default_limiter_uses_the_configured_global_budget() -> None:
    assert get_rate_limiter().global_limit == settings.global_daily_query_limit == 300


# --- F-05: settings validation and production guard ---------------------------------------

def _settings(**values) -> Settings:
    # _env_file=None: ignore backend/.env so only the given values (and env vars) count.
    return Settings(_env_file=None, **values)


@pytest.mark.parametrize("values", [
    {"rate_limit_window_seconds": 0},          # would disable the limit silently
    {"rate_limit_max_requests": 0},
    {"global_daily_query_limit": -1},
    {"trusted_proxy_hops": -1},
    {"rate_limit_store": "mem"},
    {"cors_allowed_origins": "*"},
    {"cors_allowed_origins": "http://localhost:3000/"},        # trailing slash never matches
    {"cors_allowed_origins": "https://ok.example,https://x.example/path"},
    {"app_env": "prod"},
    {"client_ip_header": "x-forwarded-for"},                   # Step 15D.1: visitors can forge these two
    {"client_ip_header": "true-client-ip"},
    {"client_ip_header": "cf-connecting-ip", "trusted_proxy_hops": 1},   # two competing identity sources
])
def test_dangerous_or_malformed_settings_are_rejected(values) -> None:
    with pytest.raises(ValidationError):
        _settings(**values)


SAFE_PRODUCTION = dict(app_env="production", debug=False, rate_limit_store="redis",
                       redis_url=SecretStr("rediss://user:pw@cache.example:6380/0"),
                       cors_allowed_origins="https://securitydocs.example", trusted_proxy_hops=1,
                       api_docs_enabled=False,
                       # Step 15A.1: production also requires both provider keys (fake values).
                       openrouter_api_key=SecretStr("sk-test-not-a-real-key"),
                       pinecone_api_key=SecretStr("pc-test-not-a-real-key"))


@pytest.mark.parametrize("override, message", [
    ({"debug": True}, "DEBUG"),
    ({"rate_limit_enabled": False}, "RATE_LIMIT_ENABLED"),
    ({"rate_limit_store": "memory"}, "RATE_LIMIT_STORE=memory"),      # amendment 2: fatal, not a warning
    ({"redis_url": None}, "REDIS_URL"),
    ({"global_daily_query_limit": 0}, "GLOBAL_DAILY_QUERY_LIMIT"),
    ({"cors_allowed_origins": "http://securitydocs.example"}, "https://"),
    ({"cors_allowed_origins": "https://localhost:3000"}, "https://"),
    ({"cors_allowed_origins": "https://127.0.0.2"}, "https://"),          # any loopback address
    ({"cors_allowed_origins": "https://0.0.0.0:8443"}, "https://"),
    ({"cors_allowed_origins": ""}, "must list the public frontend origin"),
    # Step 15A.1: missing, empty and whitespace-only keys are all refused.
    ({"openrouter_api_key": None}, "OPENROUTER_API_KEY"),
    ({"openrouter_api_key": SecretStr("")}, "OPENROUTER_API_KEY"),
    ({"openrouter_api_key": SecretStr(" \t\n")}, "OPENROUTER_API_KEY"),
    ({"pinecone_api_key": None}, "PINECONE_API_KEY"),
    ({"pinecone_api_key": SecretStr("   ")}, "PINECONE_API_KEY"),
])
def test_production_refuses_unsafe_configuration(override, message) -> None:
    with pytest.raises(ValidationError, match=message):
        _settings(**(SAFE_PRODUCTION | override))


def test_safe_production_configuration_starts_and_warns_only_on_deliberate_choices() -> None:
    assert _settings(**SAFE_PRODUCTION).production_warnings() == []
    warnings = _settings(**(SAFE_PRODUCTION | {"trusted_proxy_hops": 0, "api_docs_enabled": True,
                                               "redis_url": SecretStr("redis://h:6379/0")})).production_warnings()
    assert len(warnings) == 3


def test_production_accepts_the_client_ip_header_only_without_proxy_hops() -> None:
    by_header = SAFE_PRODUCTION | {"client_ip_header": "cf-connecting-ip"}
    # 0 hops is correct with the header, so there is nothing to warn about.
    assert _settings(**(by_header | {"trusted_proxy_hops": 0})).production_warnings() == []
    with pytest.raises(ValidationError, match="TRUSTED_PROXY_HOPS"):
        _settings(**(by_header | {"trusted_proxy_hops": 1}))


def test_client_ip_header_is_off_by_default() -> None:
    assert _settings().client_ip_header is None


def test_development_keeps_convenient_defaults() -> None:
    dev = _settings(app_env="development", debug=True)
    assert dev.production_errors() == [] and dev.rate_limit_store == "memory"


def test_development_starts_without_api_keys() -> None:
    assert _settings(app_env="development", openrouter_api_key=None, pinecone_api_key=None).production_errors() == []


def test_startup_errors_never_quote_secret_values() -> None:
    # Plain strings, as they arrive from environment variables. Keys come last because
    # pydantic shortens long inputs in the middle and would keep the end visible.
    values = dict(app_env="production", debug=True, openrouter_api_key="sk-CANARY-1", pinecone_api_key="pc-CANARY-2")
    with pytest.raises(ValidationError) as info:
        _settings(**values)
    assert "CANARY" not in str(info.value)


def test_production_config_error_messages_never_contain_the_redis_url() -> None:
    with pytest.raises(ValidationError) as info:
        _settings(**(SAFE_PRODUCTION | {"debug": True}))
    assert "pw@" not in str(info.value)


# --- F-06: security headers ---------------------------------------------------------------

@pytest.mark.parametrize("path", ["/", "/health", "/api/corpus", "/api/quota"])
def test_backend_sends_security_headers(path) -> None:
    response = _client().get(path)
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["Referrer-Policy"] == "no-referrer"
    assert response.headers["Content-Security-Policy"] == "default-src 'none'; frame-ancestors 'none'"
    assert "Strict-Transport-Security" not in response.headers      # never on local http
    if path.startswith("/api/"):
        assert response.headers["Cache-Control"] == "no-store"


def test_query_and_error_responses_also_carry_security_headers(answer_fn) -> None:
    client = _client()
    for response in (client.post("/api/query", json={"question": "Q"}),
                     client.post("/api/query", json={"question": ""}),
                     client.post("/api/query", content=b"x", headers={"Content-Type": "text/plain"})):
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["Cache-Control"] == "no-store"


def test_docs_page_may_load_its_cdn_ui_but_cannot_be_framed() -> None:
    response = _client().get("/docs")
    assert response.headers["Content-Security-Policy"] == "frame-ancestors 'none'"


def test_hsts_only_when_enabled() -> None:
    async def tiny_app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    for enabled in (False, True):
        sent = []

        async def send(message):
            sent.append(message)

        asyncio.run(SecurityHeadersMiddleware(tiny_app, hsts=enabled)(
            {"type": "http", "path": "/health", "headers": []}, None, send))
        names = {name.lower() for name, _ in sent[0]["headers"]}
        assert (b"strict-transport-security" in names) is enabled


# --- F-08: X-Forwarded-For read from every header line ------------------------------------------

def _request(*xff_lines: str, peer: str = "10.0.0.1") -> Request:
    headers = [(b"x-forwarded-for", line.encode()) for line in xff_lines]
    return Request({"type": "http", "headers": headers, "client": (peer, 1)})


def test_multiple_forwarded_for_lines_use_the_last_trusted_entry() -> None:
    # The client sent its own line first; the trusted proxy added a second line.
    assert resolve_client_ip(_request("6.6.6.6", "203.0.113.7"), trusted_proxy_hops=1) == "203.0.113.7"


def test_forwarded_headers_are_ignored_without_trusted_proxies() -> None:
    scope = {"type": "http", "client": ("198.51.100.4", 1), "headers": [
        (b"x-forwarded-for", b"1.2.3.4"), (b"forwarded", b"for=1.2.3.4"), (b"x-real-ip", b"1.2.3.4"),
        (b"x-forwarded-for", b" 5.6.7.8 ")]}
    assert resolve_client_ip(Request(scope), trusted_proxy_hops=0) == "198.51.100.4"


@pytest.mark.parametrize("header, expected", [
    ("not-an-ip", "10.0.0.1"),                         # invalid -> fall back to the peer
    ("1.2.3.4, , ,", "1.2.3.4"),                       # empty pieces ignored
    ("::ffff:203.0.113.9", "203.0.113.9"),             # IPv4-mapped IPv6 counts as IPv4
    ("2001:db8:1:2:aaaa::1", "2001:db8:1:2::/64"),     # IPv6 grouped by /64
])
def test_forwarded_value_parsing_edge_cases(header, expected) -> None:
    assert resolve_client_ip(_request(header), trusted_proxy_hops=1) == expected


def test_ipv6_rotation_inside_one_64_shares_one_quota(answer_fn) -> None:
    clients = [_client((f"2001:db8:aa:bb::{i:x}", 1)) for i in range(1, 8)]
    statuses = [c.post("/api/query", json={"question": "Q"}).status_code for c in clients]
    assert statuses == [200] * 5 + [429] * 2


# --- F-09: validation errors do not echo input ---------------------------------------------

def test_422_does_not_echo_the_submitted_input(answer_fn) -> None:
    marker = "ECHO-MARKER-" + "x" * 5000
    response = _client().post("/api/query", json={"question": {"nested": marker}})
    assert response.status_code == 422
    assert "ECHO-MARKER" not in response.text
    assert response.json()["detail"][0]["loc"] == ["body", "question"]


# --- F-10: in-memory store forgets clients that never come back -----------------------------

def test_memory_store_sweeps_expired_clients() -> None:
    store = InMemoryRateLimitStore()
    clock = FakeClock()
    for i in range(50):
        store.hit(f"{KEY_PREFIX}10.9.0.{i}", 5, DAY, clock.now)
    assert len(store._log) == 50
    clock.now += DAY + rate_limit.SWEEP_INTERVAL_S + 1
    store.hit(f"{KEY_PREFIX}new", 5, DAY, clock.now)
    assert list(store._log) == [f"{KEY_PREFIX}new"]


# --- F-12: a malformed Redis reply fails closed --------------------------------------------

def test_malformed_redis_reply_raises_store_error() -> None:
    class WeirdRedis:
        def register_script(self, script):
            return lambda keys, args: ["not", "a", "number"]

    store = RedisRateLimitStore(WeirdRedis())
    with pytest.raises(RateLimitStoreError):
        store.hit("k", 5, DAY, 1.0)
    with pytest.raises(RateLimitStoreError):
        store.peek("k", 5, DAY, 1.0)


# --- F-13: secrets redacted from log text -----------------------------------------------

def test_pinecone_message_redacts_a_key_that_straddles_the_cut(monkeypatch) -> None:
    key = "pcsk_test_" + "k" * 40
    monkeypatch.setattr(settings, "pinecone_api_key", SecretStr(key))
    message = _safe_message(RuntimeError("x" * 280 + key))      # key crosses character 300
    assert "pcsk_test_" not in message


def test_provider_error_detail_redacts_key_and_flattens_lines(monkeypatch) -> None:
    key = "sk-or-test-ECHOED-KEY"
    monkeypatch.setattr(settings, "openrouter_api_key", SecretStr(key))
    response = httpx.Response(401, json={"error": {"message": f"bad key {key}\nFAKE LOG LINE"}})
    detail = _error_detail(response)
    assert key not in detail and "\n" not in detail


# --- Abuse inputs and HTTP methods ------------------------------------------------------------

@pytest.mark.parametrize("question", [
    "What is IR-4?\x00",                    # null byte
    "IR-4\x07\x1b[31m",                     # control characters / terminal escape
    "😀" * 1000,                            # 1,000 code points of 4-byte UTF-8 (fits the byte cap)
    "<script>alert(1)</script>",
])
def test_unusual_but_valid_questions_are_handled_as_plain_text(answer_fn, question) -> None:
    response = _client().post("/api/query", json={"question": question})
    assert response.status_code == 200


@pytest.mark.parametrize("payload", [{"question": ["a"]}, {"question": 123}, {"question": None},
                                     {"q": "missing field"}, ["question"], "question"])
def test_wrong_json_shapes_are_422_and_free(answer_fn, payload) -> None:
    client = _client()
    assert client.post("/api/query", json=payload).status_code == 422
    assert answer_fn.calls == 0 and _remaining(client) == 5


def test_unexpected_fields_cannot_select_namespace_or_model(answer_fn) -> None:
    """Extra fields are ignored: the pipeline only ever receives the question string."""
    response = _client().post("/api/query", json={"question": "Q", "namespace": "baseline-v1",
                                                  "model": "openai/gpt-x", "top_k": 50})
    assert response.status_code == 200
    assert answer_fn.calls == 1
    assert answer_fn.questions == ["Q"]


@pytest.mark.parametrize("method", ["PUT", "PATCH", "DELETE"])
def test_other_methods_are_rejected_without_cost(answer_fn, method) -> None:
    response = _client().request(method, "/api/query", json={"question": "Q"})
    assert response.status_code == 405
    assert answer_fn.calls == 0


# --- Vulnerable dependency stays out (Step 15C.1) -------------------------------------------

def test_orjson_is_not_pinned_again() -> None:
    """orjson has a critical flaw without a fixed release (CVE-2026-120506)."""
    # Only the part before "==" matters; comment lines may mention the name.
    names = {line.split("==")[0].strip().lower()
             for file in ("requirements.txt", "requirements-dev.txt", "constraints.txt")
             for line in (BACKEND_DIR / file).read_text(encoding="utf-8").splitlines()
             if not line.startswith("#")}
    assert "pinecone" in names   # the files were really read
    assert "orjson" not in names


# --- API docs exposure toggle ---------------------------------------------------------------

def test_api_docs_can_be_disabled() -> None:
    """Fresh interpreter with API_DOCS_ENABLED=false: /docs, /redoc, /openapi.json are 404."""
    code = ("from fastapi.testclient import TestClient; from app.main import app; c = TestClient(app); "
            "print([c.get(p).status_code for p in ('/docs', '/redoc', '/openapi.json')])")
    env = os.environ | {"API_DOCS_ENABLED": "false", "WARMUP_ON_STARTUP": "false"}
    result = subprocess.run([sys.executable, "-c", code], cwd=BACKEND_DIR, env=env,
                            capture_output=True, text=True, timeout=120)
    assert result.stdout.strip().endswith("[404, 404, 404]"), result.stderr[-500:]
