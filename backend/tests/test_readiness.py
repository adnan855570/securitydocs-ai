"""Step 15A.1: a broken setup must fail loudly, early and for free.

Covers the corpus check, the read-only Pinecone connection, the readiness gate in
front of POST /api/query, the startup behaviour, /health under load and questions
that cannot be encoded. Everything is faked: no network, no cost.
"""

# asyncio: runs many requests at the same time inside one test.
import asyncio
# hashlib: fingerprints for the small fake documents below.
import hashlib
# threading.Event: lets a test hold "slow" questions until it says go.
import threading
from types import SimpleNamespace

# anyio: the library FastAPI uses for its pool of worker threads.
import anyio.to_thread
import httpx
import pytest
from fastapi.testclient import TestClient
from pinecone import DenseVectorField

from app.api import routes
from app.api.routes import get_answer_fn
from app.core import warmup
from app.core.config import settings
from app.core.readiness import RETRY_AFTER_SECONDS, NotReadyError, Readiness
from app.generation.llm import GenerationError
from app.ingestion.corpus_manifest import REQUIRED_DOCUMENTS, CorpusError, SourceDocument, check_corpus
from app.ingestion.structured_chunker import DOCUMENT_TITLES
from app.main import app
from app.retrieval import lexical
from app.security.rate_limit import InMemoryRateLimitStore, RateLimiter, get_rate_limiter
from app.vectorstore import pinecone_store
from app.vectorstore.pinecone_store import (
    VectorStoreError,
    VectorStoreSetupError,
    connect_index,
    ensure_index,
    require_namespace,
)
from scripts import fetch_corpus

DIMENSION = 4   # tiny vectors; the real index uses 1536


# --- Corpus check -----------------------------------------------------------------------

def _document(name: str, content: bytes) -> SourceDocument:
    """A fake manifest entry whose fingerprint matches `content`."""
    return SourceDocument(name, hashlib.sha256(content).hexdigest(), "https://publisher.example/" + name)


FAKE_CORPUS = (_document("a.pdf", b"first"), _document("b.pdf", b"second"))


def test_complete_corpus_is_accepted(tmp_path) -> None:
    # tmp_path: an empty folder pytest creates for this one test.
    (tmp_path / "a.pdf").write_bytes(b"first")
    (tmp_path / "b.pdf").write_bytes(b"second")

    check_corpus(tmp_path, FAKE_CORPUS)   # no exception


def test_missing_and_altered_documents_are_all_named(tmp_path) -> None:
    (tmp_path / "a.pdf").write_bytes(b"a different revision")

    with pytest.raises(CorpusError) as error:
        check_corpus(tmp_path, FAKE_CORPUS)

    assert "missing: b.pdf" in str(error.value)
    assert "different from the original document: a.pdf" in str(error.value)


def test_manifest_lists_exactly_the_documents_the_app_knows() -> None:
    assert {doc.filename for doc in REQUIRED_DOCUMENTS} == set(DOCUMENT_TITLES)


def test_production_index_is_not_built_from_an_incomplete_corpus(tmp_path, monkeypatch) -> None:
    def must_not_run(*args):
        raise AssertionError("chunks must not be built before the corpus check")

    monkeypatch.setattr(lexical, "DATA_DIR", tmp_path)          # an empty folder
    monkeypatch.setattr(lexical, "load_structured_chunks", must_not_run)
    # __wrapped__: the original function without lru_cache, so no cached index is used.
    with pytest.raises(CorpusError) as error:
        lexical.get_structured_index.__wrapped__()

    for document in REQUIRED_DOCUMENTS:
        assert document.filename in str(error.value)


@pytest.mark.skipif(
    not all((lexical.DATA_DIR / doc.filename).is_file() for doc in REQUIRED_DOCUMENTS),
    reason="source PDFs not available",
)
def test_real_corpus_is_the_original_one_with_2922_chunks() -> None:
    check_corpus(lexical.DATA_DIR)
    assert len(lexical.get_structured_index().chunks) == 2922


# --- Download script ----------------------------------------------------------------------

@pytest.fixture
def publisher(monkeypatch):
    """A fake publisher website: maps each URL to the bytes it serves."""
    files: dict[str, bytes] = {}

    class Response:
        """The small part of urllib's response that the script uses."""

        def __init__(self, content: bytes) -> None:
            self.content = content

        def read(self) -> bytes:
            return self.content

        # __enter__/__exit__ make "with urlopen(...) as response" work.
        def __enter__(self):
            return self

        def __exit__(self, *details) -> None:
            return None

    monkeypatch.setattr(fetch_corpus.urllib.request, "urlopen",
                        lambda request, timeout: Response(files[request.full_url]))
    return files


def test_download_saves_a_verified_document(tmp_path, publisher) -> None:
    publisher[FAKE_CORPUS[0].url] = b"first"

    fetch_corpus.download(FAKE_CORPUS[0], tmp_path)

    assert (tmp_path / "a.pdf").read_bytes() == b"first"


def test_download_refuses_a_replaced_document_and_leaves_nothing_behind(tmp_path, publisher) -> None:
    publisher[FAKE_CORPUS[0].url] = b"a newer revision"

    with pytest.raises(CorpusError, match="not the document"):
        fetch_corpus.download(FAKE_CORPUS[0], tmp_path)

    assert list(tmp_path.iterdir()) == []   # neither the wrong file nor a temporary one


def test_a_refused_download_is_explained_and_does_not_block_the_others(
        tmp_path, publisher, monkeypatch, capsys) -> None:
    publisher[FAKE_CORPUS[1].url] = b"second"       # only b.pdf can be downloaded

    def refuse_first(request, timeout):
        if request.full_url == FAKE_CORPUS[0].url:
            raise OSError("HTTP Error 403: Forbidden")
        return original(request, timeout)

    original = fetch_corpus.urllib.request.urlopen   # the fake installed by `publisher`
    monkeypatch.setattr(fetch_corpus.urllib.request, "urlopen", refuse_first)
    monkeypatch.setattr(fetch_corpus, "REQUIRED_DOCUMENTS", FAKE_CORPUS)
    monkeypatch.setattr("sys.argv", ["fetch_corpus", "--data-dir", str(tmp_path)])

    with pytest.raises(SystemExit, match="missing: a.pdf"):
        fetch_corpus.main()

    assert (tmp_path / "b.pdf").read_bytes() == b"second"
    assert FAKE_CORPUS[0].url in capsys.readouterr().out   # the link to open by hand


# --- The running app never creates Pinecone resources -------------------------------------

class FakePinecone:
    """Fake client: knows whether the index exists and records every create() call."""

    def __init__(self, exists: bool, counts: dict[str, int] | None = None) -> None:
        self.exists = exists
        self.created: list[str] = []
        self.counts = counts or {}
        self.indexes = SimpleNamespace(
            exists=lambda name: self.exists, describe=self._describe, create=self._create)

    def _describe(self, name: str):
        field = DenseVectorField(dimension=DIMENSION, metric="cosine")
        return SimpleNamespace(name=name, host="h", status=SimpleNamespace(ready=True),
                               schema=SimpleNamespace(fields={"embedding": field}))

    def _create(self, **kwargs):
        self.created.append(kwargs["name"])
        return self._describe(kwargs["name"])   # like the real SDK: create() returns the description

    def index(self, *, host: str):
        # Statistics in the SDK's shape: namespaces -> summary with a vector_count.
        summaries = {name: SimpleNamespace(vector_count=n) for name, n in self.counts.items()}
        return SimpleNamespace(describe_index_stats=lambda: SimpleNamespace(namespaces=summaries))


@pytest.fixture
def small_vectors(monkeypatch) -> None:
    monkeypatch.setattr(settings, "embedding_dimension", DIMENSION)


def test_runtime_never_creates_a_missing_index(small_vectors, monkeypatch) -> None:
    client = FakePinecone(exists=False)
    monkeypatch.setattr(pinecone_store, "get_pinecone_client", lambda: client)

    with pytest.raises(VectorStoreSetupError, match="does not exist"):
        pinecone_store.get_default_index.__wrapped__()   # the path used by the API

    assert client.created == []


def test_indexing_script_path_still_creates_the_index(small_vectors) -> None:
    client = FakePinecone(exists=False)

    ensure_index(client)

    assert client.created == [settings.pinecone_index]


@pytest.mark.parametrize("counts", [{}, {"structured-v1": 0}, {"baseline-v1": 3246}])
def test_missing_or_empty_namespace_is_a_setup_error(small_vectors, counts) -> None:
    index = connect_index(FakePinecone(exists=True, counts=counts))

    with pytest.raises(VectorStoreSetupError, match="structured-v1.*holds no vectors"):
        require_namespace(index, "structured-v1")


def test_filled_namespace_is_accepted(small_vectors) -> None:
    require_namespace(connect_index(FakePinecone(True, {"structured-v1": 2922})), "structured-v1")


# --- Readiness: remembers success, retries failures slowly ----------------------------------

def test_checks_run_once_after_success() -> None:
    calls: list[str] = []
    readiness = Readiness([lambda: calls.append("check")])

    readiness.ensure()
    readiness.ensure()

    assert calls == ["check"]


def test_failure_is_remembered_briefly_and_then_checked_again() -> None:
    now = [100.0]                      # a list, so the fake clock can be changed below
    state = {"calls": 0, "broken": True}

    def check() -> None:
        state["calls"] += 1
        if state["broken"]:
            raise VectorStoreError("index unavailable")

    readiness = Readiness([check], clock=lambda: now[0])
    for _ in range(3):                 # three requests in quick succession...
        with pytest.raises(NotReadyError, match="index unavailable"):
            readiness.ensure()
    assert state["calls"] == 1         # ...contact Pinecone only once

    state["broken"] = False
    now[0] += RETRY_AFTER_SECONDS
    readiness.ensure()                 # recovered without a restart
    assert state["calls"] == 2


# --- The API refuses questions before quota or paid work -------------------------------------

def test_unready_app_answers_503_without_using_quota(monkeypatch) -> None:
    def not_ready() -> None:
        raise NotReadyError("Pinecone index 'private-name' does not exist")

    monkeypatch.setattr(routes, "ensure_ready", not_ready)
    client = TestClient(app)

    response = client.post("/api/query", json={"question": "What is AC-2?"})

    assert response.status_code == 503
    assert "private-name" not in response.text          # details stay in the server log
    assert client.get("/api/quota").json()["remaining"] == 5
    assert client.get("/health").status_code == 200     # the process itself is alive


# --- Startup ------------------------------------------------------------------------------

def _failing_step(error: Exception):
    def step() -> None:
        raise error
    return (("broken", step),)


@pytest.mark.parametrize("error", [CorpusError("missing: x.pdf"), VectorStoreSetupError("no such index")])
def test_production_startup_stops_on_a_setup_error(monkeypatch, error) -> None:
    monkeypatch.setattr(warmup, "WARMUP_STEPS", _failing_step(error))

    monkeypatch.setattr(settings, "app_env", "production")
    with pytest.raises(type(error)):
        warmup.warm_up()

    monkeypatch.setattr(settings, "app_env", "development")
    assert warmup.warm_up()["broken"].startswith("failed")   # local development still starts


def test_production_startup_survives_a_temporary_network_error(monkeypatch) -> None:
    monkeypatch.setattr(settings, "app_env", "production")
    monkeypatch.setattr(warmup, "WARMUP_STEPS", _failing_step(VectorStoreError("timeout")))

    assert warmup.warm_up()["broken"] == "failed: VectorStoreError"


# --- /health stays fast while every worker thread is busy --------------------------------------

def test_health_answers_while_all_workers_are_blocked() -> None:
    release = threading.Event()

    def slow_answer(question: str):
        release.wait(30)               # simulates a provider that hangs
        raise GenerationError("simulated", "timeout")

    # A large quota, so the limiter does not stop the simulated traffic.
    limiter = RateLimiter(InMemoryRateLimitStore(), 1000, 86_400)
    app.dependency_overrides[get_answer_fn] = lambda: slow_answer
    app.dependency_overrides[get_rate_limiter] = lambda: limiter

    async def scenario() -> int:
        workers = anyio.to_thread.current_default_thread_limiter()
        # ASGITransport calls the app directly, without opening a network port.
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            questions = [asyncio.create_task(client.post("/api/query", json={"question": "q?"}))
                         for _ in range(60)]
            try:
                async with asyncio.timeout(20):
                    while workers.borrowed_tokens < workers.total_tokens:
                        await asyncio.sleep(0.01)      # wait until no worker is free
                async with asyncio.timeout(2):         # a blocked /health would fail here
                    response = await client.get("/health")
            finally:
                release.set()                          # let the slow questions finish
                await asyncio.gather(*questions)
        return response.status_code

    try:
        assert asyncio.run(scenario()) == 200
    finally:
        app.dependency_overrides.clear()


# --- Questions that cannot be encoded ------------------------------------------------------

@pytest.fixture
def asked():
    """Replace the pipeline with a fake that records the questions it receives."""
    questions: list[str] = []

    def answer(question: str):
        questions.append(question)
        raise GenerationError("simulated", "timeout")   # 504 is enough: the question was accepted

    app.dependency_overrides[get_answer_fn] = lambda: answer
    yield questions
    app.dependency_overrides.clear()


def test_broken_unicode_is_a_client_error_and_free(asked) -> None:
    client = TestClient(app)

    # \\ud800 is half of a two-part character: valid JSON, but not valid text.
    response = client.post("/api/query", content=b'{"question": "What is AC-2 \\ud800?"}',
                           headers={"Content-Type": "application/json"})

    assert response.status_code == 422
    assert response.json()["detail"] == "Question contains invalid characters"
    assert asked == []                                           # no retrieval, no model call
    assert client.get("/api/quota").json()["remaining"] == 5     # no quota used


@pytest.mark.parametrize("question", [
    "ما هي متطلبات AC-2؟", "什么是零信任？", "AC-2 کیا ہے؟", "¿Qué exige IR-4?", "What is AC-2? 🔐",
])
def test_international_questions_are_accepted_unchanged(asked, question) -> None:
    assert TestClient(app).post("/api/query", json={"question": question}).status_code == 504
    assert asked == [question]
