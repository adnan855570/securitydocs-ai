"""Authoritative server-side quota for the public demo (Step 13).

Policy: at most `limit` ACCEPTED questions per client IP in any rolling window
of `window_s` seconds (default 5 per 24 h). "Rolling" means each request
counts for exactly 24 h after it was made (a sliding log), not until midnight.

The check happens in FastAPI, before any embedding / Pinecone / Gemini call, so
a rejected request costs nothing. A browser-only limit would be no protection:
anyone can call the API directly.

Storage is behind a tiny interface so the counting rules stay the same everywhere:

    InMemoryRateLimitStore  one Python process only: local development and tests
                            (lost on restart, not shared between workers).
    RedisRateLimitStore     shared by every worker/replica and survives restarts;
                            one atomic Lua script per request. No Redis is
                            provisioned yet: the production store is chosen in Step 15.
"""

import math
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
# dataclass(frozen=True): a small read-only value object with a generated __init__.
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

from app.core.config import settings

# Every key gets this prefix so the limiter never collides with other data.
KEY_PREFIX = "ratelimit:query:"
# Step 14: ONE shared key counts accepted queries of ALL clients together (the
# global cost ceiling). It cannot collide with a client key, which always
# starts with KEY_PREFIX.
GLOBAL_KEY = "ratelimit:global"
# The in-memory store forgets clients whose entries all expired at most this often.
SWEEP_INTERVAL_S = 60


class RateLimitStoreError(Exception):
    """The quota store could not be reached; the API refuses the request (fail closed)."""


@dataclass(frozen=True)
class RateLimitResult:
    """The quota state of one client after a check."""

    allowed: bool            # True = this request may run
    limit: int               # requests allowed per window
    remaining: int           # requests still available in the current window
    reset_after_s: int       # seconds until the oldest counted request expires (0 = none counted)
    # Step 14: True = refused because the GLOBAL budget is used up (the
    # client itself still had quota); the API answers 503 instead of 429.
    budget_exhausted: bool = False


class RateLimitStore(Protocol):
    """Anything with these two methods can store quota counts ("duck typing").

    hit:  atomically drop expired entries, count, and record this request
          ONLY if the count is below the limit. Atomic = two concurrent
          requests can never both take the last free slot.
    peek: the same numbers without recording anything (for GET /api/quota).
    Times are seconds since the Unix epoch (floats).
    """

    def hit(self, key: str, limit: int, window_s: int, now: float) -> RateLimitResult: ...

    def peek(self, key: str, limit: int, window_s: int, now: float) -> RateLimitResult: ...


def _reset_after(oldest: float | None, window_s: int, now: float) -> int:
    """Whole seconds until the oldest counted request leaves the window (rounded up)."""
    if oldest is None:
        return 0
    return max(0, math.ceil(oldest + window_s - now))


class InMemoryRateLimitStore:
    """Sliding log per key in a dict, guarded by one lock (single process only)."""

    def __init__(self) -> None:
        # key -> timestamps of counted requests, oldest first. deque = a list
        # that is fast to pop from the front.
        self._log: dict[str, deque[float]] = {}
        # A Lock lets only one thread at a time run the "with" blocks below, so
        # check-then-record cannot interleave between FastAPI worker threads.
        self._lock = threading.Lock()
        self._last_sweep = 0.0

    def _sweep(self, window_s: int, now: float) -> None:
        """Forget clients whose newest entry has expired (Step 14; caller holds the lock).

        Without this, a client that never comes back keeps its key until the
        process restarts, so many one-off IPs would slowly grow memory.
        Runs at most once per SWEEP_INTERVAL_S, so the cost stays negligible.
        """
        if now - self._last_sweep < SWEEP_INTERVAL_S:
            return
        self._last_sweep = now
        # list(...) copies the keys first: a dict must not change size while being looped over.
        for key in list(self._log):
            entries = self._log[key]
            # entries[-1] is the NEWEST timestamp; if even that one expired, all did.
            if not entries or entries[-1] <= now - window_s:
                del self._log[key]

    def _expire(self, key: str, window_s: int, now: float) -> deque[float]:
        entries = self._log.setdefault(key, deque())
        # Drop timestamps at least one full window old (they no longer count).
        while entries and entries[0] <= now - window_s:
            entries.popleft()
        return entries

    def _result(self, key: str, allowed: bool, limit: int, window_s: int, now: float) -> RateLimitResult:
        entries = self._log[key]
        result = RateLimitResult(allowed, limit, max(0, limit - len(entries)),
                                 _reset_after(entries[0] if entries else None, window_s, now))
        if not entries:
            del self._log[key]   # keep memory bounded: no empty entries
        return result

    def hit(self, key: str, limit: int, window_s: int, now: float) -> RateLimitResult:
        with self._lock:
            self._sweep(window_s, now)
            entries = self._expire(key, window_s, now)
            allowed = len(entries) < limit
            if allowed:
                entries.append(now)
            return self._result(key, allowed, limit, window_s, now)

    def peek(self, key: str, limit: int, window_s: int, now: float) -> RateLimitResult:
        with self._lock:
            entries = self._expire(key, window_s, now)
            return self._result(key, len(entries) < limit, limit, window_s, now)


# Runs INSIDE Redis as one indivisible step (Redis executes a script without
# interleaving other commands), so concurrent requests cannot both pass the check.
# KEYS[1] = key; ARGV = now_ms, window_ms, limit, unique member.
# A sorted set holds one member per counted request, scored by its time (ms).
_HIT_SCRIPT = """
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', tonumber(ARGV[1]) - tonumber(ARGV[2]))
local count = redis.call('ZCARD', KEYS[1])
local allowed = 0
if count < tonumber(ARGV[3]) then
  redis.call('ZADD', KEYS[1], ARGV[1], ARGV[4])
  count = count + 1
  allowed = 1
end
redis.call('PEXPIRE', KEYS[1], ARGV[2])
local oldest = redis.call('ZRANGE', KEYS[1], 0, 0, 'WITHSCORES')
return {allowed, count, oldest[2] or false}
"""

# Read-only variant: counts entries newer than now - window, records nothing.
# '(' before a score means "strictly greater than" in Redis range commands.
_PEEK_SCRIPT = """
local floor = '(' .. (tonumber(ARGV[1]) - tonumber(ARGV[2]))
local count = redis.call('ZCOUNT', KEYS[1], floor, '+inf')
local oldest = redis.call('ZRANGEBYSCORE', KEYS[1], floor, '+inf', 'WITHSCORES', 'LIMIT', 0, 1)
return {count, oldest[2] or false}
"""


class RedisRateLimitStore:
    """Shared sliding-log store in Redis (or any Redis-compatible service)."""

    def __init__(self, client) -> None:
        # `client` is a redis.Redis (production) or fakeredis.FakeRedis (tests).
        # register_script sends the Lua once and then calls it by its hash.
        self._hit = client.register_script(_HIT_SCRIPT)
        self._peek = client.register_script(_PEEK_SCRIPT)

    def hit(self, key: str, limit: int, window_s: int, now: float) -> RateLimitResult:
        now_ms, window_ms = int(now * 1000), window_s * 1000
        # uuid4().hex makes every member unique, so two requests in the same
        # millisecond are still counted separately.
        member = f"{now_ms}-{uuid.uuid4().hex}"
        try:
            allowed, count, oldest_ms = self._hit(keys=[key], args=[now_ms, window_ms, limit, member])
            # Step 14: converting the reply is inside the try as well, so a
            # malformed reply also fails CLOSED as RateLimitStoreError (503).
            oldest = float(oldest_ms) / 1000 if oldest_ms else None
            remaining = max(0, limit - int(count))
        except Exception as exc:  # noqa: BLE001 - any Redis/network/reply failure
            # Only the exception type: connection errors can contain the URL.
            raise RateLimitStoreError(f"Rate-limit store unavailable ({type(exc).__name__})") from exc
        return RateLimitResult(bool(allowed), limit, remaining, _reset_after(oldest, window_s, now))

    def peek(self, key: str, limit: int, window_s: int, now: float) -> RateLimitResult:
        try:
            count, oldest_ms = self._peek(keys=[key], args=[int(now * 1000), window_s * 1000])
            oldest = float(oldest_ms) / 1000 if oldest_ms else None
            count = int(count)
        except Exception as exc:  # noqa: BLE001
            raise RateLimitStoreError(f"Rate-limit store unavailable ({type(exc).__name__})") from exc
        return RateLimitResult(count < limit, limit, max(0, limit - count), _reset_after(oldest, window_s, now))


class RateLimiter:
    """The policy (limit, window, clock) applied to one store."""

    def __init__(self, store: RateLimitStore, limit: int, window_s: int,
                 clock: Callable[[], float] = time.time, enabled: bool = True,
                 global_limit: int = 0) -> None:
        self.store = store
        self.limit = limit
        self.window_s = window_s
        # Injected clock: tests pass a fake one to "travel" 24 h in an instant.
        self.clock = clock
        self.enabled = enabled
        # Step 14: accepted queries of ALL clients per rolling window (0 = no ceiling).
        self.global_limit = global_limit

    def consume(self, client_id: str) -> RateLimitResult:
        """Count one accepted request for this client, if its quota AND the global budget allow.

        Order matters (Step 14):
        1. peek the global budget: if it is already used up, refuse WITHOUT
           spending the client's own quota;
        2. count the request against the client (atomic per-client check);
        3. count it against the global budget (atomic shared check).
        A client that is over its own limit stops at step 2, so it can never
        burn the shared budget for everyone else. If two last requests race
        past step 1, step 3 still refuses one of them (the client's slot from
        step 2 then stays used: rare, and it never lets extra paid work run).
        """
        if not self.enabled:
            return RateLimitResult(True, self.limit, self.limit, 0)
        now = self.clock()
        if self.global_limit:
            budget = self.store.peek(GLOBAL_KEY, self.global_limit, self.window_s, now)
            if not budget.allowed:
                return self._budget_refusal(client_id, budget, now)
        result = self.store.hit(KEY_PREFIX + client_id, self.limit, self.window_s, now)
        if result.allowed and self.global_limit:
            budget = self.store.hit(GLOBAL_KEY, self.global_limit, self.window_s, now)
            if not budget.allowed:
                return RateLimitResult(False, result.limit, result.remaining, budget.reset_after_s,
                                       budget_exhausted=True)
        return result

    def _budget_refusal(self, client_id: str, budget: RateLimitResult, now: float) -> RateLimitResult:
        """Refusal because the global budget is gone; reports the client's untouched quota."""
        mine = self.store.peek(KEY_PREFIX + client_id, self.limit, self.window_s, now)
        return RateLimitResult(False, mine.limit, mine.remaining, budget.reset_after_s, budget_exhausted=True)

    def status(self, client_id: str) -> RateLimitResult:
        """Current quota without counting anything."""
        if not self.enabled:
            return RateLimitResult(True, self.limit, self.limit, 0)
        return self.store.peek(KEY_PREFIX + client_id, self.limit, self.window_s, self.clock())


def build_store(kind: str) -> RateLimitStore:
    """Create the configured store ("memory" or "redis")."""
    if kind == "memory":
        return InMemoryRateLimitStore()
    if kind == "redis":
        if settings.redis_url is None:
            raise RuntimeError("RATE_LIMIT_STORE=redis requires REDIS_URL")
        # Imported only here: local development never needs a Redis connection.
        import redis
        client = redis.Redis.from_url(settings.redis_url.get_secret_value(),
                                      socket_timeout=2, socket_connect_timeout=2)
        return RedisRateLimitStore(client)
    raise RuntimeError(f"Unknown RATE_LIMIT_STORE '{kind}' (use 'memory' or 'redis')")


@lru_cache(maxsize=1)
def get_rate_limiter() -> RateLimiter:
    """FastAPI dependency: ONE limiter per process, built from settings.

    lru_cache makes it a process-wide singleton (the in-memory store must be
    shared by all requests). Tests call get_rate_limiter.cache_clear() for a
    fresh limiter.
    """
    return RateLimiter(build_store(settings.rate_limit_store), settings.rate_limit_max_requests,
                       settings.rate_limit_window_seconds, enabled=settings.rate_limit_enabled,
                       global_limit=settings.global_daily_query_limit)
