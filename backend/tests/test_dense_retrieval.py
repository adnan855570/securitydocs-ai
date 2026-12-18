"""Tests for app.retrieval.dense.

NO test contacts OpenRouter or Pinecone:
- embed_text is replaced (monkeypatched) by a fake that returns a fixed vector;
- the Pinecone index is a tiny fake class that records the search arguments
  and returns prepared matches built with the SDK's real Document class.
"""

# SimpleNamespace builds a throwaway object with attributes (e.g. .matches).
from types import SimpleNamespace
from typing import Any

import pytest
# Real SDK classes: Document = one search match; ApiError = an SDK failure.
from pinecone import Document
from pinecone.errors import ApiError

from app.core.config import settings
from app.embeddings.openrouter import EmbeddingError
from app.models.document import RetrievalResult
# Import the module itself so monkeypatch can replace names inside it.
from app.retrieval import dense
from app.retrieval.dense import RetrievalError, retrieve
from app.vectorstore.pinecone_store import VectorStoreError

DIMENSION = 4  # tiny vectors keep tests readable; the real index uses 1536
QUERY_VECTOR = [0.1, 0.2, 0.3, 0.4]


def _match(**overrides: Any) -> Document:
    """Build a Pinecone match exactly as the SDK would hand it to us."""
    record = {
        "_id": "nist-sp-800-63b-4-p36-c1",
        "_score": 0.5632,
        "text": "Multi-factor authentication requires...",
        "source": "nist-sp-800-63b-4.pdf",
        "page_number": 36.0,   # Pinecone returns numbers as floats
        "document_type": "pdf",
        "chunk_index": 1.0,
    }
    # | merges dicts; keys in overrides win (None simulates a missing field).
    merged = record | overrides
    # Drop keys set to None so the field is truly absent, like a bad record.
    return Document({key: value for key, value in merged.items() if value is not None})


class FakeIndex:
    """Stands in for a Pinecone Index: records search kwargs, returns matches."""

    def __init__(self, matches: list[Document] | None = None, error: Exception | None = None) -> None:
        self.search_calls: list[dict[str, Any]] = []
        self.matches = matches if matches is not None else [_match()]
        self.error = error
        # The real SDK exposes search as index.documents.search(...).
        self.documents = SimpleNamespace(search=self._search)

    def _search(self, **kwargs: Any) -> Any:
        self.search_calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(matches=self.matches)


# autouse=True: this fixture runs automatically before EVERY test in the file.
@pytest.fixture(autouse=True)
def fake_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    # monkeypatch.setattr changes a value for one test and restores it after.
    monkeypatch.setattr(settings, "embedding_dimension", DIMENSION)
    monkeypatch.setattr(settings, "pinecone_namespace", "test-namespace")


# A fixture that other tests request by naming it as a parameter.
@pytest.fixture
def embed_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace the real (paid) embedding call; return the list of queries it got."""
    calls: list[str] = []

    def fake_embed_text(text: str) -> list[float]:
        calls.append(text)
        return QUERY_VECTOR

    # Patch the name INSIDE dense.py, because that's the one retrieve() calls.
    monkeypatch.setattr(dense, "embed_text", fake_embed_text)
    return calls


# --- Validation happens before any API call -----------------------------------

# parametrize runs the same test once per value in the list.
@pytest.mark.parametrize("query", ["", "   \n\t "])
def test_empty_or_whitespace_query_is_rejected(query: str, embed_calls: list[str]) -> None:
    # pytest.raises passes only if the block raises this error type.
    with pytest.raises(ValueError, match="empty"):
        retrieve(query, index=FakeIndex())

    assert embed_calls == []  # no embedding credits spent on a bad request


@pytest.mark.parametrize("top_k", [0, -1, 51])
def test_invalid_top_k_is_rejected(top_k: int, embed_calls: list[str]) -> None:
    with pytest.raises(ValueError, match="top_k"):
        retrieve("What is MFA?", top_k=top_k, index=FakeIndex())

    assert embed_calls == []


# --- Embedding and search arguments -------------------------------------------

def test_query_is_embedded_exactly_once(embed_calls: list[str]) -> None:
    retrieve("What is MFA?", index=FakeIndex())

    assert embed_calls == ["What is MFA?"]


def test_wrong_query_vector_dimension_is_rejected_before_search(monkeypatch: pytest.MonkeyPatch) -> None:
    # lambda = tiny inline function; this fake returns a 3-number vector.
    monkeypatch.setattr(dense, "embed_text", lambda text: [0.1, 0.2, 0.3])
    index = FakeIndex()

    with pytest.raises(RetrievalError, match="3 dimensions, expected 4"):
        retrieve("What is MFA?", index=index)

    assert index.search_calls == []  # Pinecone never queried


def test_search_uses_configured_namespace_top_k_and_query_vector(embed_calls: list[str]) -> None:
    index = FakeIndex()

    retrieve("What is MFA?", top_k=7, index=index)

    call = index.search_calls[0]
    assert call["namespace"] == "test-namespace"
    assert call["top_k"] == 7
    # The dense clause scores against the "embedding" field with OUR vector.
    clause = call["score_by"][0]
    assert clause.field == "embedding"
    assert clause.values == QUERY_VECTOR


def test_explicit_namespace_is_passed_to_pinecone(embed_calls: list[str]) -> None:
    index = FakeIndex()

    retrieve("What is MFA?", index=index, namespace="cleaned-v1")

    # The experiment namespace overrides the configured default for this call only.
    assert index.search_calls[0]["namespace"] == "cleaned-v1"


def test_default_namespace_is_unchanged_baseline(embed_calls: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    # model_fields holds each setting's declared default (independent of .env).
    assert type(settings).model_fields["pinecone_namespace"].default == "baseline-v1"
    # Use that default instead of the fixture's "test-namespace".
    monkeypatch.setattr(settings, "pinecone_namespace", "baseline-v1")
    index = FakeIndex()

    retrieve("What is MFA?", index=index)

    assert index.search_calls[0]["namespace"] == "baseline-v1"


def test_embedding_vectors_are_never_requested_or_returned(embed_calls: list[str]) -> None:
    index = FakeIndex()

    results = retrieve("What is MFA?", index=index)

    assert "embedding" not in index.search_calls[0]["include_fields"]
    # model_dump() lists every field of the result model.
    assert "embedding" not in results[0].model_dump()


# --- Converting matches into RetrievalResult ----------------------------------

def test_matches_become_retrieval_results_in_ranking_order(embed_calls: list[str]) -> None:
    matches = [_match(), _match(_id="cisa-p2-c0", _score=0.41, source="cisa.pdf", page_number=2.0, chunk_index=0.0)]

    results = retrieve("What is MFA?", index=FakeIndex(matches))

    assert results[0] == RetrievalResult(
        vector_id="nist-sp-800-63b-4-p36-c1",
        score=0.5632,                       # similarity score preserved unchanged
        text="Multi-factor authentication requires...",
        source="nist-sp-800-63b-4.pdf",
        page_number=36,
        document_type="pdf",
        chunk_index=1,
    )
    assert [r.vector_id for r in results] == ["nist-sp-800-63b-4-p36-c1", "cisa-p2-c0"]


def test_float_metadata_is_normalized_to_int(embed_calls: list[str]) -> None:
    result = retrieve("What is MFA?", index=FakeIndex([_match(page_number=2.0, chunk_index="0.0")]))[0]

    # type() is checked, not just equality: 2.0 == 2 is True in Python.
    assert type(result.page_number) is int and result.page_number == 2
    assert type(result.chunk_index) is int and result.chunk_index == 0


def test_missing_metadata_raises_clear_error(embed_calls: list[str]) -> None:
    with pytest.raises(RetrievalError, match=r"'nist-sp-800-63b-4-p36-c1' is missing fields: \['source'\]"):
        retrieve("What is MFA?", index=FakeIndex([_match(source=None)]))


# --- Errors from external services --------------------------------------------

def test_pinecone_error_becomes_vector_store_error(embed_calls: list[str]) -> None:
    index = FakeIndex(error=ApiError("Service unavailable", 503, reason="Unavailable"))

    with pytest.raises(VectorStoreError, match="Pinecone failed to search documents"):
        retrieve("What is MFA?", index=index)


def test_embedding_error_propagates_and_skips_search(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing_embed(text: str) -> list[float]:
        raise EmbeddingError("OpenRouter returned HTTP 401: invalid key")

    monkeypatch.setattr(dense, "embed_text", failing_embed)
    index = FakeIndex()

    with pytest.raises(EmbeddingError, match="HTTP 401"):
        retrieve("What is MFA?", index=index)

    assert index.search_calls == []


# --- Step 8: optional structural fields ------------------------------------------

def test_structural_fields_are_requested_but_never_the_vector(embed_calls: list[str]) -> None:
    index = FakeIndex()

    retrieve("What does IA-2 require?", index=index)

    fields = index.search_calls[0]["include_fields"]
    assert {"page_end", "control_id", "chunking"} <= set(fields)  # <= on sets = "is subset of"
    assert "embedding" not in fields


def test_structured_match_keeps_page_range_and_structure(embed_calls: list[str]) -> None:
    match = _match(
        _id="nist-sp-800-53-r5-p159-s0", chunking="structured", page_end=160.0,
        control_id="IA-2", control_title="IDENTIFICATION AND AUTHENTICATION (ORGANIZATIONAL USERS)",
    )

    [result] = retrieve("What does IA-2 require?", index=FakeIndex([match]))

    assert result.chunking == "structured"
    assert result.page_end == 160  # float from Pinecone -> int
    assert result.control_id == "IA-2"


def test_baseline_match_without_structural_fields_still_validates(embed_calls: list[str]) -> None:
    # Records in baseline-v1 / cleaned-v1 have none of the Step 8 fields.
    [result] = retrieve("What is MFA?", index=FakeIndex())

    assert result.chunking == "recursive"
    assert result.page_end is None and result.control_id is None
