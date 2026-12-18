"""Is the app able to answer real questions? (Step 15A.1)

Before this check, a wrong index name, an empty namespace or a missing PDF was
not noticed: answers quietly came from keyword search alone. Now everything the
retrieval pipeline needs is verified BEFORE a question is accepted, so a broken
setup gives a clear 503 and costs the visitor nothing (no quota, no paid call).

Success is remembered for the life of the process. A failure is remembered for a
short time only, so the app recovers by itself but repeated requests cannot be
used to send Pinecone a check each.
"""

# threading.Lock: lets only one worker thread run the checks at a time.
import threading
import time
from collections.abc import Callable, Sequence

from app.ingestion.corpus_manifest import CorpusError
from app.retrieval.lexical import STRUCTURED_NAMESPACE, get_structured_index
from app.vectorstore.pinecone_store import VectorStoreError, get_default_index, require_namespace

# After a failed check, wait this long before contacting Pinecone again.
RETRY_AFTER_SECONDS = 30


class NotReadyError(Exception):
    """The corpus or the vector store is unavailable, so no question can be answered."""


def check_corpus_index() -> None:
    """The five PDFs are present and unchanged, and the BM25 index can be built."""
    get_structured_index()


def check_vector_store() -> None:
    """The Pinecone index exists and the namespace we search contains vectors."""
    # Read-only: this path never creates an index or a namespace.
    require_namespace(get_default_index(), STRUCTURED_NAMESPACE)


class Readiness:
    """Runs the checks once, then remembers the result."""

    def __init__(self, checks: Sequence[Callable[[], None]], clock: Callable[[], float] = time.monotonic) -> None:
        self._checks = checks
        # clock is a parameter so tests can move time forward without sleeping.
        self._clock = clock
        self._lock = threading.Lock()
        self._ready = False
        self._failed_at: float | None = None   # when the last attempt failed
        self._reason = ""                      # why it failed (for the server log)

    def ensure(self) -> None:
        """Return if everything is available, otherwise raise NotReadyError."""
        if self._ready:
            return   # the normal case: no lock and no network call
        # "with lock": other threads wait here instead of repeating the same checks.
        with self._lock:
            if self._ready:
                return   # another thread finished the checks while we waited
            if self._failed_at is not None and self._clock() - self._failed_at < RETRY_AFTER_SECONDS:
                raise NotReadyError(self._reason)
            try:
                for check in self._checks:
                    check()
            except (CorpusError, VectorStoreError) as exc:
                self._failed_at = self._clock()
                self._reason = str(exc)
                raise NotReadyError(self._reason) from exc
            self._ready = True


# One shared instance per process, used by the API and by the startup warm-up.
_readiness = Readiness((check_corpus_index, check_vector_store))


def ensure_ready() -> None:
    """Raise NotReadyError unless the corpus and the vector store are usable."""
    _readiness.ensure()
