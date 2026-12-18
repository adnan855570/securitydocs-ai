"""Tests for app.vectorstore.pinecone_store.

NO test contacts Pinecone. The SDK client and index are replaced by tiny fake
classes that record what they were asked to do and return canned answers,
so we can check our logic (IDs, records, batching, validation, error
handling) for free and offline.
"""

# SimpleNamespace builds a throwaway object with attributes (fake SDK replies).
from types import SimpleNamespace
from typing import Any

import pytest
# Real SDK classes used to build realistic fakes: a schema field and an API error.
from pinecone import DenseVectorField
from pinecone.errors import ApiError
from pydantic import SecretStr

from app.core.config import settings
from app.models.document import DocumentChunkMetadata, EmbeddedChunk
from app.vectorstore.pinecone_store import (
    VectorStoreError,
    ensure_index,
    get_namespace_vector_count,
    get_pinecone_client,
    make_vector_id,
    to_pinecone_record,
    upsert_records,
    validate_index,
)

FAKE_KEY = "pc-test-not-a-real-key"
DIMENSION = 4  # tiny vectors keep tests readable; the real index uses 1536


# autouse=True: runs before every test; monkeypatch undoes the changes after.
@pytest.fixture(autouse=True)
def fake_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "pinecone_api_key", SecretStr(FAKE_KEY))
    monkeypatch.setattr(settings, "embedding_dimension", DIMENSION)
    monkeypatch.setattr(settings, "pinecone_index", "test-index")


def _metadata(source: str = "nist-sp-800-63b-4.pdf", page: int = 36, chunk: int = 1) -> DocumentChunkMetadata:
    return DocumentChunkMetadata(source=source, page_number=page, chunk_index=chunk)


def _embedded(vector: list[float] | None = None) -> EmbeddedChunk:
    return EmbeddedChunk(
        text="Multi-factor authentication...",
        metadata=_metadata(),
        embedding=vector or [0.1, 0.2, 0.3, 0.4],
    )


def _index_description(dimension: int = DIMENSION, metric: str = "cosine", ready: bool = True) -> Any:
    """Fake of the IndexModel returned by describe()/create()."""
    return SimpleNamespace(
        name="test-index",
        host="test-index-abc.svc.pinecone.io",
        status=SimpleNamespace(ready=ready),
        schema=SimpleNamespace(fields={"embedding": DenseVectorField(dimension=dimension, metric=metric)}),
    )


class FakeIndex:
    """Records documents.upsert calls instead of sending them anywhere."""

    def __init__(self, error: Exception | None = None) -> None:
        self.upsert_batches: list[list[dict]] = []
        self.error = error
        # Mimics the SDK shape index.documents.upsert(...).
        self.documents = SimpleNamespace(upsert=self._upsert_documents)

    # "*" forces keyword arguments, matching how our code calls the real SDK.
    def _upsert_documents(self, *, namespace: str, documents: list[dict]) -> Any:
        # Optionally simulate Pinecone failing.
        if self.error:
            raise self.error
        self.upsert_batches.append(documents)
        return SimpleNamespace(upserted_count=len(documents))

    def describe_index_stats(self) -> Any:
        return SimpleNamespace(namespaces={"baseline-v1": SimpleNamespace(vector_count=3246)})


class FakeClient:
    """Fake Pinecone client exposing just .indexes.{exists,describe,create} and .index()."""

    def __init__(self, exists: bool, description: Any) -> None:
        self.created_with: dict | None = None
        self.connected_host: str | None = None

        # Records the arguments create() was called with, for assertions.
        def create(**kwargs: Any) -> Any:
            self.created_with = kwargs
            return description

        # lambdas return the canned answers chosen by each test.
        self.indexes = SimpleNamespace(
            exists=lambda name: exists,
            describe=lambda name: description,
            create=create,
        )

    def index(self, *, host: str) -> FakeIndex:
        self.connected_host = host
        return FakeIndex()


# --- Deterministic IDs ------------------------------------------------------

def test_vector_id_is_readable_and_matches_expected_format() -> None:
    assert make_vector_id(_metadata()) == "nist-sp-800-63b-4-p36-c1"


def test_same_identity_always_gives_same_id() -> None:
    # Two separately-built metadata objects, as on two different indexing runs.
    assert make_vector_id(_metadata()) == make_vector_id(_metadata())


# parametrize: run the test once per alternative metadata below.
@pytest.mark.parametrize(
    "other",
    [
        _metadata(source="nist-sp-800-53-r5.pdf"),  # different source
        _metadata(page=37),                          # different page
        _metadata(chunk=2),                          # different chunk
    ],
)
def test_different_identity_gives_different_id(other: DocumentChunkMetadata) -> None:
    assert make_vector_id(other) != make_vector_id(_metadata())


def test_vector_id_is_ascii_safe() -> None:
    vector_id = make_vector_id(_metadata(source="CISA Zero Trust (v2).PDF"))

    assert vector_id == "cisa-zero-trust-v2-p36-c1"


# --- Record conversion ------------------------------------------------------

def test_embedded_chunk_converts_to_pinecone_record() -> None:
    record = to_pinecone_record(_embedded(), expected_dimension=DIMENSION)

    assert record == {
        "_id": "nist-sp-800-63b-4-p36-c1",          # deterministic ID
        "embedding": [0.1, 0.2, 0.3, 0.4],          # vector values, unchanged
        "text": "Multi-factor authentication...",   # metadata...
        "source": "nist-sp-800-63b-4.pdf",
        "page_number": 36,
        "document_type": "pdf",
        "chunk_index": 1,
    }


def test_wrong_embedding_dimension_is_rejected() -> None:
    # pytest.raises: passes only if VectorStoreError is raised with this message.
    with pytest.raises(VectorStoreError, match="3 dimensions, expected 4"):
        to_pinecone_record(_embedded([0.1, 0.2, 0.3]), expected_dimension=DIMENSION)


# --- Index validation ---------------------------------------------------------

def test_valid_index_passes_validation() -> None:
    validate_index(_index_description(), expected_dimension=DIMENSION)  # no exception


def test_index_with_wrong_dimension_is_rejected() -> None:
    with pytest.raises(VectorStoreError, match="stores 768-dimensional vectors"):
        validate_index(_index_description(dimension=768), expected_dimension=DIMENSION)


def test_index_with_wrong_metric_is_rejected() -> None:
    with pytest.raises(VectorStoreError, match="metric 'euclidean'"):
        validate_index(_index_description(metric="euclidean"), expected_dimension=DIMENSION)


def test_index_that_is_not_ready_is_rejected() -> None:
    with pytest.raises(VectorStoreError, match="not ready"):
        validate_index(_index_description(ready=False), expected_dimension=DIMENSION)


def test_missing_index_is_created_with_correct_dimension_and_metric() -> None:
    client = FakeClient(exists=False, description=_index_description())

    ensure_index(client)

    field = client.created_with["schema"]["fields"]["embedding"]
    assert field == {"type": "dense_vector", "dimension": DIMENSION, "metric": "cosine"}
    assert client.created_with["name"] == "test-index"


def test_existing_index_is_not_recreated() -> None:
    client = FakeClient(exists=True, description=_index_description())

    ensure_index(client)

    assert client.created_with is None
    assert client.connected_host == "test-index-abc.svc.pinecone.io"


def test_existing_incompatible_index_fails_before_connecting() -> None:
    client = FakeClient(exists=True, description=_index_description(dimension=768))

    with pytest.raises(VectorStoreError):
        ensure_index(client)

    assert client.connected_host is None  # no vectors could ever be written


# --- Batching and stats -------------------------------------------------------

def test_upsert_splits_records_into_batches() -> None:
    index = FakeIndex()
    records = [{"_id": f"r{i}", "embedding": [0.0] * DIMENSION} for i in range(120)]

    upserted = upsert_records(index, records, namespace="baseline-v1", batch_size=50)

    assert upserted == 120
    assert [len(batch) for batch in index.upsert_batches] == [50, 50, 20]
    # Order and content preserved across batches.
    assert [r["_id"] for batch in index.upsert_batches for r in batch] == [f"r{i}" for i in range(120)]


def test_namespace_vector_count_is_read_from_stats() -> None:
    assert get_namespace_vector_count(FakeIndex(), "baseline-v1") == 3246
    assert get_namespace_vector_count(FakeIndex(), "missing-namespace") == 0


# --- Errors -------------------------------------------------------------------

def test_pinecone_api_error_becomes_vector_store_error_without_key() -> None:
    # Simulate an SDK error whose text (worst case) contains the API key.
    sdk_error = ApiError(f"Unauthorized for key {FAKE_KEY}", 401, reason="Unauthorized")
    index = FakeIndex(error=sdk_error)

    # "as error" captures the exception so we can check the key was redacted.
    with pytest.raises(VectorStoreError, match="Pinecone failed to upsert vectors") as error:
        upsert_records(index, [{"_id": "a", "embedding": [0.0] * DIMENSION}], namespace="baseline-v1")

    assert FAKE_KEY not in str(error.value)
    assert "***" in str(error.value)


def test_missing_api_key_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "pinecone_api_key", None)

    with pytest.raises(VectorStoreError, match="PINECONE_API_KEY is not set"):
        get_pinecone_client()


# --- Step 8: structured chunks ------------------------------------------------------

def _structured_metadata(**fields: Any) -> DocumentChunkMetadata:
    """Metadata as the structured chunker builds it (only some fields detected)."""
    return DocumentChunkMetadata(
        source="nist-sp-800-53-r5.pdf", page_number=159, chunk_index=0,
        chunking="structured", page_end=160, **fields,
    )


def test_structured_chunk_gets_s_marker_in_its_id() -> None:
    # "s" instead of "c": a structured ID can never collide with a recursive one.
    assert make_vector_id(_structured_metadata()) == "nist-sp-800-53-r5-p159-s0"
    assert make_vector_id(_metadata()) == "nist-sp-800-63b-4-p36-c1"  # recursive IDs unchanged


def test_structured_record_stores_detected_fields_and_omits_missing_ones() -> None:
    chunk = EmbeddedChunk(
        text="IA-2 ...",
        metadata=_structured_metadata(control_id="IA-2", control_family="IA"),
        embedding=[0.1, 0.2, 0.3, 0.4],
    )

    record = to_pinecone_record(chunk, expected_dimension=DIMENSION)

    assert record["_id"] == "nist-sp-800-53-r5-p159-s0"
    assert record["chunking"] == "structured"
    assert (record["page_end"], record["control_id"]) == (160, "IA-2")
    # Undetected optional fields are absent (Pinecone metadata can't store null).
    assert "csf_category" not in record
    assert None not in record.values()


def test_recursive_record_has_no_step_8_fields() -> None:
    # Baseline/cleaned records keep exactly their pre-Step-8 shape.
    record = to_pinecone_record(_embedded(), expected_dimension=DIMENSION)

    assert "chunking" not in record
    assert "page_end" not in record
