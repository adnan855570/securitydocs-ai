"""FastAPI entry point for the SecurityDocs RAG API."""

import logging
# asynccontextmanager turns a generator function into an "async with"-able
# context manager: code before `yield` runs at startup, code after at shutdown.
from contextlib import asynccontextmanager

# FastAPI: the web framework class; one instance = one web application.
from fastapi import FastAPI
# run_in_threadpool: run blocking (non-async) code without freezing the event loop.
from fastapi.concurrency import run_in_threadpool
# CORSMiddleware: lets browsers on the allowed origins (the Next.js frontend) call this API.
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

# Step 11: POST /api/query (grounded answers with citations); Step 13: /api/quota, /api/corpus.
from app.api.routes import router as query_router
# Shared settings object (reads backend/.env). Importing it already refuses an
# unsafe APP_ENV=production configuration (Step 14, Settings.production_errors).
from app.core.config import settings
from app.core.warmup import warm_up
from app.security.headers import SecurityHeadersMiddleware
from app.security.rate_limit import get_rate_limiter
from app.security.request_limits import RequestGuardMiddleware

# uvicorn's own logger prints to the console by default, so startup timings are visible.
logger = logging.getLogger("uvicorn.error")

# Browsers only let JavaScript read these response headers if the API "exposes" them.
EXPOSED_HEADERS = ["RateLimit-Limit", "RateLimit-Remaining", "RateLimit-Reset", "RateLimit-Policy", "Retry-After"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup work: build the BM25 index and open connections once (Step 13).

    Without this, the first user's question paid ~11 s of BM25 build and ~3 s
    of Pinecone setup. The cost has not disappeared: it moved to server start
    and is logged here. Disabled in tests (WARMUP_ON_STARTUP=false).
    """
    for warning in settings.production_warnings():
        logger.warning("Production configuration: %s", warning)
    # Step 14: build the rate limiter NOW, outside the forgiving warm-up, so a
    # broken store CONFIGURATION (unknown store, missing or malformed REDIS_URL)
    # stops the server at startup. The Redis client connects lazily, so an
    # unreachable Redis is only noticed on the first query, which then fails
    # closed (503) without any paid work.
    get_rate_limiter()
    if settings.warmup_on_startup:
        # warm_up() is blocking; run it in a worker thread so the event loop stays free.
        timings = await run_in_threadpool(warm_up)
        logger.info("SecurityDocs warm-up (ms): %s", timings)
    yield   # the application serves requests while suspended here


# (A wildcard "*" CORS origin is refused by Settings validation since Step 14.)

# Step 14: API_DOCS_ENABLED=false turns off the interactive docs and the schema.
_docs = settings.api_docs_enabled

# Create the application. title/description/version appear on /docs.
# uvicorn finds this object via "app.main:app" (module path : variable name).
app = FastAPI(
    title="SecurityDocs RAG API",
    description=(
        "Backend for SecurityDocs AI: grounded, cited answers to questions about "
        "NIST and CISA cybersecurity guidance (hybrid retrieval + reranking + LLM)."
    ),
    version="0.2.0",
    # debug=True shows detailed error pages; controlled by DEBUG in .env.
    debug=settings.debug,
    lifespan=lifespan,
    # None = route not created at all (404).
    docs_url="/docs" if _docs else None,
    redoc_url="/redoc" if _docs else None,
    openapi_url="/openapi.json" if _docs else None,
)


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc: RequestValidationError) -> JSONResponse:
    """422 for malformed bodies WITHOUT echoing the submitted input back (Step 14, F-09).

    FastAPI's default 422 includes an "input" field with whatever the client
    sent; we keep only where (loc), what (msg) and the error type.
    """
    errors = [{"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")}
              for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


# Middleware order: the LAST added runs FIRST (outermost). Requests flow
# SecurityHeaders -> CORS -> RequestGuard -> routes, so every response
# (including a guard's 413/415/403) gets security headers and CORS headers.

# Step 14: body-size cap + cross-site POST rules, before any body is parsed.
app.add_middleware(RequestGuardMiddleware, allowed_origins=settings.cors_origins)

# CORS (Step 13): only the configured frontend origins; no cookies/credentials
# are used, only JSON with a Content-Type header, and only GET/POST.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
    expose_headers=EXPOSED_HEADERS,
    max_age=600,   # browsers may cache the preflight answer for 10 minutes
)

# Step 14: security headers on every response; HSTS only in production (HTTPS).
app.add_middleware(SecurityHeadersMiddleware, hsts=settings.app_env == "production")

# Attach the /api routes defined in app/api/routes.py.
app.include_router(query_router)


# Decorator: registers the function below as the handler for GET "/".
@app.get("/")
def root() -> dict[str, str]:
    """Confirm the API is running."""
    # FastAPI converts the returned dict into a JSON response automatically.
    return {"message": "SecurityDocs RAG API is running"}


# Used by Render (and later Docker) to check that the service is alive.
@app.get("/health")
async def health() -> dict[str, str]:
    """Health check endpoint for hosting platforms.

    `async def` on purpose (Step 15A.1): FastAPI runs a plain `def` in a pool of
    about 40 worker threads that slow questions can fill, so the check had to wait
    and the platform could restart a working app. An async handler runs directly on
    the event loop. It must therefore never do blocking work (no network, no files).
    uvicorn starts answering only after the startup warm-up has finished.
    """
    return {"status": "healthy"}
