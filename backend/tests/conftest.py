"""Shared pytest setup (Step 13), loaded by pytest before any test module.

1. Environment overrides are set BEFORE the app is imported, because the
   `settings` object reads the environment once, at import time. Environment
   variables win over backend/.env, so tests never depend on local config:
   - no startup warm-up (it would build the BM25 index and call Pinecone),
   - the in-memory rate-limit store with the public-demo policy (5 / 24 h),
   - no trusted proxy (X-Forwarded-For ignored).
2. Every test gets a FRESH rate limiter, so quota used by one test never
   leaks into another.
3. The readiness check (Step 15A.1) is replaced by "ready", because the real one
   contacts Pinecone. tests/test_readiness.py tests it with fakes.
"""

import os

# os.environ[...] = ... sets an environment variable for this test process only.
os.environ["WARMUP_ON_STARTUP"] = "false"
os.environ["RATE_LIMIT_ENABLED"] = "true"
os.environ["RATE_LIMIT_STORE"] = "memory"
os.environ["RATE_LIMIT_MAX_REQUESTS"] = "5"
os.environ["RATE_LIMIT_WINDOW_SECONDS"] = "86400"
os.environ["TRUSTED_PROXY_HOPS"] = "0"
os.environ["CORS_ALLOWED_ORIGINS"] = "http://localhost:3000,http://127.0.0.1:3000"
# Step 14: a fixed, non-production environment (a local APP_ENV=production .env
# would otherwise make the app refuse to import), the default global budget,
# and the interactive docs on (one test switches them off in a subprocess).
os.environ["APP_ENV"] = "test"
os.environ["DEBUG"] = "false"
os.environ["GLOBAL_DAILY_QUERY_LIMIT"] = "300"
os.environ["API_DOCS_ENABLED"] = "true"

import pytest  # noqa: E402 - must come after the environment is prepared

from app.api import routes  # noqa: E402
from app.security.rate_limit import get_rate_limiter  # noqa: E402


@pytest.fixture(autouse=True)
def search_backend_is_ready(monkeypatch):
    """API tests never contact Pinecone: the readiness check always succeeds."""
    # monkeypatch restores the real function after each test.
    monkeypatch.setattr(routes, "ensure_ready", lambda: None)


@pytest.fixture(autouse=True)
def fresh_rate_limiter():
    """Empty quota store before and after every test.

    get_rate_limiter is lru_cache'd (one limiter per process); cache_clear()
    forgets it, so the next request builds a new, empty one.
    """
    get_rate_limiter.cache_clear()
    yield
    get_rate_limiter.cache_clear()
