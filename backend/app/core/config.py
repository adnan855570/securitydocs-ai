"""Application settings loaded from environment variables and backend/.env."""

import re
from typing import Literal

# SecretStr: a string wrapper that hides its value when printed or logged.
# Field(ge=..., le=...): numeric bounds checked when the settings are loaded.
from pydantic import Field, SecretStr, field_validator, model_validator
# BaseSettings: a Pydantic model that fills its fields from environment variables.
from pydantic_settings import BaseSettings, SettingsConfigDict


# Inheriting BaseSettings turns each field below into a configurable setting.
class Settings(BaseSettings):
    """All configurable values; each field can be overridden by an env var."""

    # model_config tells pydantic-settings WHERE and HOW to read values.
    # Env var names are matched case-insensitively: APP_NAME -> app_name.
    model_config = SettingsConfigDict(
        # Read backend/.env (path is relative to where you run the command).
        env_file=".env",
        env_file_encoding="utf-8",
        # .env.example already lists future keys (LLM_MODEL, DATABASE_URL, ...);
        # ignore them until we add matching fields here.
        extra="ignore",
        # Treat "EMBEDDING_MODEL=" (blank) as "not set" so the default below
        # is used, instead of an empty model name.
        env_ignore_empty=True,
        # Validation errors normally quote the input values, which can include API
        # keys. Hide them, so a failed startup never writes a key to the logs (Step 15A.1).
        hide_input_in_errors=True,
    )

    # "name: type = default" declares a setting, its type and its default.
    app_name: str = "SecurityDocs RAG API"
    # Step 14: "production" switches on the strict startup checks below
    # (production_errors) and production-only headers such as HSTS.
    app_env: Literal["development", "test", "production"] = "development"
    # Pydantic converts "true"/"false" text from .env into a real bool.
    debug: bool = False

    # SecretStr hides the value when printed or logged ("**********").
    # The real key is read only via .get_secret_value(), at the moment it's sent.
    # None = not configured; the embedding client raises a clear error then.
    openrouter_api_key: SecretStr | None = None

    # The ONE place the embedding model is chosen. Documents and queries must
    # use the same model, and changing it means re-embedding the whole corpus.
    embedding_model: str = "openai/text-embedding-3-small"

    # Vector length produced by embedding_model (verified: 1536 for
    # text-embedding-3-small). The Pinecone index must use exactly this
    # dimension; change both together if the model changes.
    embedding_dimension: int = 1536

    # Step 11: the ONE place the answer-generation (chat) model is chosen.
    # Env var: OPENROUTER_GENERATION_MODEL. Locked for the Step 11 experiment;
    # the app never switches to another model on its own (no fallback).
    openrouter_generation_model: str = "google/gemini-3.1-flash-lite"

    # Pinecone: persistent vector storage.
    pinecone_api_key: SecretStr | None = None
    # Index names: 1-45 chars, lowercase letters, digits and hyphens.
    pinecone_index: str = "securitydocs-rag"
    # Namespaces partition one index. Each chunking/retrieval experiment gets
    # its own namespace so their vectors never mix ("baseline-v1" = the
    # original recursive 1000/200 chunks).
    pinecone_namespace: str = "baseline-v1"

    # --- Step 13: public-demo safeguards ------------------------------------
    # Authoritative server-side quota for POST /api/query: at most
    # rate_limit_max_requests ACCEPTED questions per client IP in any rolling
    # window of rate_limit_window_seconds (86400 s = 24 h).
    rate_limit_enabled: bool = True
    # ge=1 (Step 14): a window of 0 seconds would silently switch the limit
    # off (every entry expires immediately), and a limit of 0 blocks everyone.
    rate_limit_max_requests: int = Field(5, ge=1)
    rate_limit_window_seconds: int = Field(86_400, ge=1)
    # Step 14: limit on QUESTIONS (not money) for ALL clients together, in the same rolling
    # window (a sliding log, like the per-IP limit; not a calendar day). Many
    # IPs each using their own 5 queries can never exceed this. 0 = no ceiling.
    global_daily_query_limit: int = Field(300, ge=0)
    # "memory" = one process only (local development, tests);
    # "redis" = shared by all workers/replicas (production; no store provisioned yet).
    # Literal: any other value is rejected when the settings load.
    rate_limit_store: Literal["memory", "redis"] = "memory"
    # Connection URL of the shared store, e.g. redis://host:6379/0 (may hold a password).
    redis_url: SecretStr | None = None
    # How many reverse proxies in front of the API append to X-Forwarded-For.
    # 0 = trust no forwarding header and use the direct TCP peer address (local
    # development). The production value must be verified against the hosting
    # provider's current documentation before deployment (Step 15).
    trusted_proxy_hops: int = Field(0, ge=0, le=10)
    # Step 15D.1: read the visitor's address from this header instead (on Render:
    # cf-connecting-ip). Safe ONLY where the host guarantees the header, see
    # app/security/client_ip.py. Literal: headers that visitors can forge are refused.
    client_ip_header: Literal["cf-connecting-ip"] | None = None
    # Browser origins allowed to call the API (comma-separated). Never "*".
    cors_allowed_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    # Build the BM25 index and open the Pinecone index when the API starts,
    # instead of during the first user's request. Tests switch this off.
    warmup_on_startup: bool = True
    # Step 14: serve the interactive API docs (/docs, /redoc, /openapi.json).
    # Useful locally; the Step 15 recommendation for the public deployment is false.
    api_docs_enabled: bool = True

    @property
    def cors_origins(self) -> list[str]:
        """cors_allowed_origins split into a clean list (blank entries dropped)."""
        # A list comprehension with a filter: strip each piece, keep non-empty ones.
        return [origin.strip() for origin in self.cors_allowed_origins.split(",") if origin.strip()]

    @field_validator("cors_allowed_origins")
    @classmethod
    def _origins_are_exact(cls, value: str) -> str:
        """Every origin must be exactly scheme://host[:port] (Step 14).

        Browsers send the Origin header in exactly that form, and CORS compares
        it as a plain string, so "http://localhost:3000/" (trailing slash) or a
        path would silently never match. "*" would allow every website.
        """
        for origin in (part.strip() for part in value.split(",") if part.strip()):
            if not _ORIGIN_PATTERN.fullmatch(origin):
                raise ValueError(f"CORS origin must look like https://host[:port] with no path: {origin!r}")
        return value

    @model_validator(mode="after")
    def _one_source_of_client_identity(self) -> "Settings":
        """Two ways to find the visitor's address would be ambiguous: allow one (Step 15D.1)."""
        if self.client_ip_header and self.trusted_proxy_hops > 0:
            raise ValueError("CLIENT_IP_HEADER and TRUSTED_PROXY_HOPS are alternatives: "
                             "set TRUSTED_PROXY_HOPS=0 when CLIENT_IP_HEADER is used")
        return self

    @model_validator(mode="after")
    def _refuse_unsafe_production(self) -> "Settings":
        """APP_ENV=production refuses to start with a dangerous configuration (Step 14).

        Raising here makes `settings = Settings()` fail at import time, so a
        misconfigured server never accepts a single request.
        """
        problems = self.production_errors()
        if problems:
            raise ValueError("Unsafe production configuration: " + "; ".join(problems))
        return self

    def production_errors(self) -> list[str]:
        """Settings that are unsafe for the public deployment (empty outside production)."""
        if self.app_env != "production":
            return []   # local development and tests keep their convenient defaults
        problems = []
        if self.debug:
            problems.append("DEBUG must be false (debug mode shows tracebacks to clients)")
        if not self.rate_limit_enabled:
            problems.append("RATE_LIMIT_ENABLED must be true (the public API has paid costs)")
        if self.rate_limit_store == "memory":
            # A per-process store is reset by every restart and multiplied by every
            # worker/replica, so the quota would not really hold (Step 14 amendment).
            problems.append("RATE_LIMIT_STORE=memory is not allowed; use a shared atomic store (redis)")
        if self.rate_limit_store == "redis" and self.redis_url is None:
            problems.append("RATE_LIMIT_STORE=redis requires REDIS_URL")
        # Step 15A.1: without both keys the server would start and look healthy while
        # every question fails. Only the NAME is reported, never the value.
        if _is_blank(self.openrouter_api_key):
            problems.append("OPENROUTER_API_KEY must be set")
        if _is_blank(self.pinecone_api_key):
            problems.append("PINECONE_API_KEY must be set")
        if self.global_daily_query_limit == 0:
            problems.append("GLOBAL_DAILY_QUERY_LIMIT must be > 0 (query budget for all visitors together)")
        if not self.cors_origins:
            problems.append("CORS_ALLOWED_ORIGINS must list the public frontend origin")
        for origin in self.cors_origins:
            if not origin.startswith("https://") or _is_local_origin(origin):
                problems.append(f"CORS origin {origin!r} must be a public https:// origin")
        return problems

    def production_warnings(self) -> list[str]:
        """Settings that need a deliberate Step 15 decision; logged, not fatal."""
        if self.app_env != "production":
            return []
        warnings = []
        if self.trusted_proxy_hops == 0 and not self.client_ip_header:
            warnings.append("TRUSTED_PROXY_HOPS=0 and no CLIENT_IP_HEADER: behind a reverse proxy, "
                            "visitors would be identified by the proxy's IP")
        if self.api_docs_enabled:
            warnings.append("API_DOCS_ENABLED=true: /docs, /redoc and /openapi.json are public")
        if self.redis_url is not None and not self.redis_url.get_secret_value().startswith("rediss://"):
            warnings.append("REDIS_URL does not use TLS (rediss://); acceptable only on a private network")
        return warnings


# scheme://host[:port] and nothing else: no path, no trailing slash, no "*".
_ORIGIN_PATTERN = re.compile(r"https?://[A-Za-z0-9.-]+(:\d{1,5})?")


def _is_blank(secret: SecretStr | None) -> bool:
    """True if a secret is missing, empty or only whitespace."""
    # strip() removes spaces, tabs and newlines, so "   " counts as blank.
    return secret is None or not secret.get_secret_value().strip()


def _is_local_origin(origin: str) -> bool:
    """True for development hosts: localhost, any 127.x.x.x loopback, 0.0.0.0."""
    host = origin.split("://", 1)[-1].split(":", 1)[0].lower()
    # bandit B104 ("bind to all interfaces") is a false positive here: "0.0.0.0" is only
    # COMPARED, to refuse it as a production origin; nothing binds to it.
    return host == "localhost" or host.endswith(".localhost") or host.startswith("127.") or host == "0.0.0.0"  # nosec B104


# Single shared instance; import this instead of creating new Settings().
# Created once at import time, which is when .env is read.
settings = Settings()
