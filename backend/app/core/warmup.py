"""Startup warm-up: pay one-time initialisation when the API starts (Step 13).

Before Step 13 the FIRST question of a process paid ~11 s to build the BM25
index from the PDFs, plus Pinecone connection setup. Warming up at startup
moves that cost out of the first user's request. Nothing here changes what
the caches contain: they are the same lru_cache'd objects the pipeline uses
later. No paid model call is made (no embedding, no rerank, no generation).
"""

import logging
from collections.abc import Callable
from time import perf_counter

from app.core.config import settings
from app.core.readiness import ensure_ready
from app.embeddings.openrouter import get_shared_http_client
from app.ingestion.corpus_manifest import CorpusError
from app.retrieval.lexical import get_structured_index
from app.retrieval.reranked import get_default_reranker
from app.vectorstore.pinecone_store import VectorStoreSetupError, get_default_index

logger = logging.getLogger(__name__)

# Problems that waiting cannot fix: wrong or missing PDFs, or no usable Pinecone index.
SETUP_ERRORS = (CorpusError, VectorStoreSetupError)

# (label, function): each function is cached, so calling it here fills the cache.
WARMUP_STEPS: tuple[tuple[str, Callable[[], object]], ...] = (
    ("bm25_index", get_structured_index),           # read + clean + chunk PDFs, build BM25 (~11 s)
    ("pinecone_index", get_default_index),          # client + describe/validate index (~3 s)
    ("readiness", ensure_ready),                    # namespace holds vectors; result is remembered
    ("reranker_client", get_default_reranker),      # Pinecone inference client (no call)
    ("openrouter_client", get_shared_http_client),  # pooled HTTP client (no request)
)


def warm_up() -> dict[str, float | str]:
    """Run every warm-up step; return each step's duration in ms (or its error type).

    A failing step (e.g. Pinecone briefly unreachable) is logged, NOT raised: the
    API still starts, and the step simply runs again on the first real request
    (lru_cache does not remember exceptions).

    Step 15A.1 exception: in production a SETUP error stops startup. The hosting
    platform then keeps the previous working version instead of replacing it with
    one that cannot answer anything.
    """
    timings: dict[str, float | str] = {}
    started_all = perf_counter()
    for label, step in WARMUP_STEPS:
        started = perf_counter()
        try:
            step()
            timings[label] = round((perf_counter() - started) * 1000, 1)
        except Exception as exc:  # noqa: BLE001 - startup must survive a provider hiccup
            # Only the error TYPE is logged: SDK messages can contain request details.
            timings[label] = f"failed: {type(exc).__name__}"
            logger.warning("Warm-up step %s failed (%s); it will run on first use", label, type(exc).__name__)
            # ensure_ready wraps the original error; __cause__ is that original ("raise ... from exc").
            problem = exc if isinstance(exc, SETUP_ERRORS) else exc.__cause__
            if isinstance(problem, SETUP_ERRORS):
                # Our own setup messages are safe to show: no key, no request details.
                logger.error("Setup problem: %s", problem)
                if settings.app_env == "production":
                    raise
    timings["total"] = round((perf_counter() - started_all) * 1000, 1)
    logger.info("Startup warm-up finished: %s", timings)
    return timings
