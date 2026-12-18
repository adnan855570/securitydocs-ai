"""Store and search embedded chunks in Pinecone, a hosted vector database.

OpenRouter turns text into vectors; Pinecone STORES those vectors persistently
and searches them by similarity. This module is the only place that talks to
Pinecone: connect, create/validate the index, build records, upsert, search,
stats. No PDF parsing, chunking or embedding happens here.
"""

# Splits a long list into fixed-size batches (itertools.batched).
import itertools
# Regular expressions, used to turn filenames into safe IDs.
import re
# Callable = "something you can call"; Sequence = list-like, read-only type hint.
from collections.abc import Callable, Sequence
# lru_cache(maxsize=1) on a no-argument function = "compute once, reuse afterwards".
from functools import lru_cache
# Path gives easy access to a filename's stem ("report" from "report.pdf").
from pathlib import Path
# Any = "any type"; used where the SDK's objects are loosely typed.
from typing import Any

# Official Pinecone SDK (v10) classes:
# DenseVectorField - schema field type; DenseVectorQuery - "score by vector" clause;
# Document - one search match; Index - handle to one index; IndexModel - index
# description; Pinecone - the API client.
from pinecone import DenseVectorField, DenseVectorQuery, Document, Index, IndexModel, Pinecone
# Base class of every error the Pinecone SDK raises.
from pinecone.errors import PineconeError

# Our settings (API key, index name, dimension, ...) loaded from backend/.env.
from app.core.config import settings
from app.models.document import DocumentChunkMetadata, EmbeddedChunk

# Must match how our local experiment compared vectors (cosine similarity).
# The metric is fixed when an index is created and can never be changed.
INDEX_METRIC = "cosine"

# Serverless ("managed") deployment: Pinecone sizes capacity automatically.
# aws/us-east-1 is the region available on Pinecone's free Starter plan.
INDEX_CLOUD = "aws"
INDEX_REGION = "us-east-1"

# Name of the vector field in the index schema (Pinecone SDK v10 style).
DENSE_FIELD_NAME = "embedding"

# Max seconds to wait for a new index to become ready.
INDEX_READY_TIMEOUT_SECONDS = 300

# Records per upsert request. Pinecone allows up to 1,000 records but at most
# 2 MB per request. A 1536-float vector is ~20-30 KB once encoded, so 100
# records could exceed 2 MB; 50 stays safely under the limit.
UPSERT_BATCH_SIZE = 50

# Compiled once: matches every run of characters that is NOT a-z or 0-9.
_NON_ID_CHARS = re.compile(r"[^a-z0-9]+")


# A custom exception: subclassing Exception gives it a distinct, catchable type.
class VectorStoreError(Exception):
    """Pinecone is misconfigured, unreachable, or rejected a request.

    Messages never contain the API key.
    """


# A subclass: code that catches VectorStoreError also catches this one.
class VectorStoreSetupError(VectorStoreError):
    """The index or namespace is missing, empty or incompatible (Step 15A.1).

    Retrying cannot fix this, unlike a network problem: someone must correct the
    configuration or run the indexing script. Production startup stops on it.
    """


# --- Connecting and preparing the index -------------------------------------

def get_pinecone_client() -> Pinecone:
    """Create a Pinecone API client from the configured API key."""
    # Fail early with a helpful message instead of an opaque 401 later.
    if settings.pinecone_api_key is None:
        raise VectorStoreError("PINECONE_API_KEY is not set. Add it to backend/.env.")
    # get_secret_value() unwraps the SecretStr only at the moment it's needed.
    return Pinecone(api_key=settings.pinecone_api_key.get_secret_value())


@lru_cache(maxsize=1)
def get_default_index() -> Index:
    """The configured index, connected and validated ONCE per process (Step 13).

    Before Step 13 every query created a Pinecone client (~0.7 s) and re-described
    and re-validated the index (~2.5 s). The index object keeps its HTTP
    connection pool, so reusing it also speeds up the search itself. The index
    name, dimension and metric checks are exactly those of ensure_index.
    If connecting fails, lru_cache stores nothing and the next call tries again.

    Step 15A.1: uses connect_index, so the running app can never create an index.
    """
    return connect_index(get_pinecone_client())


def connect_index(client: Pinecone) -> Index:
    """Return a handle to the configured index; NEVER create it (Step 15A.1).

    Creating a missing index here would hide a typo in PINECONE_INDEX: searches
    in the new, empty index succeed but find nothing. Only ensure_index, used by
    scripts/index_corpus.py, may create one.

    An EXISTING index is validated before use: inserting 1536-d vectors into
    an index built for another dimension or metric would either fail or,
    worse, produce meaningless similarity scores later.
    """
    name = settings.pinecone_index
    if not _call("check whether the index exists", client.indexes.exists, name):
        raise VectorStoreSetupError(
            f"Pinecone index '{name}' does not exist. Check PINECONE_INDEX, "
            "or build the index with scripts.index_corpus."
        )
    # Existing index: just read its description (dimension, metric, host...).
    description = _call("describe the index", client.indexes.describe, name)
    return _open_index(client, description)


def _open_index(client: Pinecone, description: IndexModel) -> Index:
    """Validate a described index and return a handle to it."""
    # Refuse to continue if the index can't hold our vectors.
    validate_index(description, expected_dimension=settings.embedding_dimension)
    # Connecting by host skips an extra "where is this index?" lookup per call.
    return _call("connect to the index", client.index, host=description.host)


def ensure_index(client: Pinecone) -> Index:
    """Create the configured index if it is missing, then connect to it.

    For the indexing script ONLY. Everything else uses connect_index.
    """
    name = settings.pinecone_index
    if _call("check whether the index exists", client.indexes.exists, name):
        return connect_index(client)
    # create() blocks until the index is ready (or the timeout passes),
    # so we never upsert into an index that is still being provisioned.
    description = _call(
        "create the index",
        client.indexes.create,
        name=name,
        # schema: one dense vector field named "embedding" (1536 floats, cosine).
        schema={
            "fields": {
                DENSE_FIELD_NAME: {
                    "type": "dense_vector",
                    "dimension": settings.embedding_dimension,
                    "metric": INDEX_METRIC,
                }
            }
        },
        # deployment: where Pinecone hosts the index (serverless on AWS).
        deployment={"deployment_type": "managed", "cloud": INDEX_CLOUD, "region": INDEX_REGION},
        timeout=INDEX_READY_TIMEOUT_SECONDS,
    )
    return _open_index(client, description)


def validate_index(description: IndexModel, expected_dimension: int) -> None:
    """Fail with a clear explanation if the index can't hold our vectors."""
    # getattr(obj, name, None) reads an attribute, or None if it doesn't exist.
    fields = getattr(description.schema, "fields", None) or {}
    # Keep only the dense vector fields from the schema.
    dense_fields = [field for field in fields.values() if isinstance(field, DenseVectorField)]
    if len(dense_fields) != 1:
        raise VectorStoreSetupError(
            f"Index '{description.name}' has {len(dense_fields)} dense vector fields; expected 1."
        )

    field = dense_fields[0]
    # Vectors of the wrong length can't be stored or compared.
    if field.dimension != expected_dimension:
        raise VectorStoreSetupError(
            f"Index '{description.name}' stores {field.dimension}-dimensional vectors, but "
            f"{settings.embedding_model} produces {expected_dimension}-dimensional vectors. "
            "Set PINECONE_INDEX to a new index name (it will be created), or delete the old index."
        )

    metric = getattr(field.metric, "value", field.metric)  # enum or plain string
    if str(metric).lower() != INDEX_METRIC:
        raise VectorStoreSetupError(
            f"Index '{description.name}' uses metric '{metric}', expected '{INDEX_METRIC}'. "
            "The metric can't be changed; use a different PINECONE_INDEX."
        )

    if not description.status.ready:
        raise VectorStoreError(f"Index '{description.name}' exists but is not ready yet; retry shortly.")


# --- Building records ---------------------------------------------------------

def make_vector_id(metadata: DocumentChunkMetadata) -> str:
    """Build a stable, readable ID from the chunk's identity.

    Same (source, page_number, chunk_index) -> same ID, every run. That's what
    makes re-indexing safe: Pinecone's upsert REPLACES a record with an
    existing ID instead of adding a duplicate.

    "nist-sp-800-63b-4.pdf", page 36, chunk 1 -> "nist-sp-800-63b-4-p36-c1"

    Structured chunks (Step 8) use "s" instead of "c": "nist-sp-800-53-r5-p159-s0"
    = the first structured chunk STARTING on page 159. The different letter
    makes it impossible to mistake a structured ID for a recursive one,
    even though both chunkers number chunks per page.
    """
    # stem drops ".pdf"; lower() + sub() turn other characters into "-";
    # strip("-") removes hyphens left at either end.
    source_slug = _NON_ID_CHARS.sub("-", Path(metadata.source).stem.lower()).strip("-")
    # A filename made only of symbols would produce an empty, useless ID.
    if not source_slug:
        raise ValueError(f"Cannot build a vector ID from source '{metadata.source}'")
    # Conditional expression: "s" for structured chunks, otherwise "c".
    marker = "s" if metadata.chunking == "structured" else "c"
    return f"{source_slug}-p{metadata.page_number}-{marker}{metadata.chunk_index}"


def to_pinecone_record(embedded_chunk: EmbeddedChunk, expected_dimension: int) -> dict[str, Any]:
    """Convert an EmbeddedChunk into a Pinecone document.

    Our index has a document schema (SDK v10), so a record is ONE flat dict:
      "_id"        -> the deterministic vector ID
      "embedding"  -> the vector VALUES (the schema's dense_vector field)
      every other key -> METADATA stored alongside the vector
    """
    # Catch a wrong-length vector here, with a clear message, not as a 400 later.
    if len(embedded_chunk.embedding) != expected_dimension:
        raise VectorStoreError(
            f"Embedding has {len(embedded_chunk.embedding)} dimensions, expected {expected_dimension}"
        )

    return {
        "_id": make_vector_id(embedded_chunk.metadata),
        DENSE_FIELD_NAME: embedded_chunk.embedding,
        # Metadata is returned with every search result later. Storing the
        # chunk TEXT here means a search hit already contains what the LLM
        # needs to read; source/page_number become the citation, and any
        # field can be used as a search filter (e.g. source = "...800-53...").
        "text": embedded_chunk.text,
        # model_dump() turns the Pydantic metadata into a dict; ** spreads its
        # keys (source, page_number, document_type, chunk_index) into this dict.
        **_metadata_fields(embedded_chunk.metadata),
    }


def _metadata_fields(metadata: DocumentChunkMetadata) -> dict[str, Any]:
    """Metadata keys to store in Pinecone for one chunk.

    exclude_none=True drops optional structural fields that were not detected:
    Pinecone metadata cannot hold null values, and an absent key is honest.
    Recursive chunks also leave out "chunking", so their records stay exactly
    as they were before Step 8 (baseline-v1 / cleaned-v1 format).
    """
    # A set literal {...} of field names to skip; empty set() = skip nothing.
    skip = {"chunking"} if metadata.chunking == "recursive" else set()
    return metadata.model_dump(exclude_none=True, exclude=skip)


# --- Writing, searching and reading stats -------------------------------------

def upsert_records(
    index: Index,
    records: Sequence[dict[str, Any]],
    namespace: str,
    batch_size: int = UPSERT_BATCH_SIZE,
) -> int:
    """Upsert records in batches; returns how many Pinecone confirmed.

    Batching sends many vectors per HTTP request, so 3,246 vectors take ~65
    round trips instead of 3,246.
    """
    upserted_total = 0
    # batched() yields tuples of up to batch_size records, in order.
    for batch in itertools.batched(records, batch_size):
        # Document-schema indexes accept writes only through the documents
        # API; the older index.upsert(vectors=...) endpoint is rejected (400).
        response = _call(
            "upsert vectors",
            index.documents.upsert,
            namespace=namespace,      # which partition of the index to write to
            documents=list(batch),    # the flat records built by to_pinecone_record
        )
        # Pinecone reports how many it stored; anything less is a silent loss.
        if response.upserted_count != len(batch):
            raise VectorStoreError(
                f"Pinecone confirmed {response.upserted_count} of {len(batch)} vectors in a batch"
            )
        upserted_total += response.upserted_count
    return upserted_total


def search_documents(
    index: Index,
    namespace: str,
    query_vector: list[float],
    top_k: int,
    fields: Sequence[str],
) -> list[Document]:
    """Return the top_k stored documents closest to query_vector, best first.

    namespace: Which partition of the index to search.
    query_vector: The embedded question (same length as the index dimension).
    top_k: How many nearest documents to return.
    fields: Stored fields to return with each match (never the vector itself).
    """
    response = _call(
        "search documents",
        # Document-schema indexes are searched through the documents API.
        index.documents.search,
        namespace=namespace,
        # score_by: rank documents by cosine similarity between our query
        # vector and each document's "embedding" field.
        score_by=[DenseVectorQuery(field=DENSE_FIELD_NAME, values=query_vector)],
        top_k=top_k,
        # include_fields: only these fields come back; omitting "embedding"
        # keeps 1536 floats per match off the network.
        include_fields=list(fields),
        # A metadata filter (e.g. filter={"source": {"$eq": "..."}}) could be
        # passed here later; baseline retrieval searches everything.
    )
    # Matches arrive already sorted from most to least similar.
    return list(response.matches)


def get_namespace_vector_count(index: Index, namespace: str) -> int:
    """Vectors currently stored in a namespace (stats can lag writes by seconds)."""
    stats = _call("read index stats", index.describe_index_stats)
    # .get() returns None (instead of raising) when the namespace doesn't exist yet.
    summary = stats.namespaces.get(namespace)
    return summary.vector_count if summary else 0


def require_namespace(index: Index, namespace: str) -> None:
    """Raise VectorStoreSetupError if the namespace is missing or empty (Step 15A.1).

    Pinecone answers a search in an unknown namespace with "no matches", not with
    an error. Emptiness is therefore checked here, once, from the index statistics.
    A later search that finds nothing in a filled namespace stays a normal result.
    """
    if get_namespace_vector_count(index, namespace) == 0:
        raise VectorStoreSetupError(
            f"Pinecone namespace '{namespace}' in index '{settings.pinecone_index}' holds no vectors. "
            "Check PINECONE_INDEX, or fill the namespace with scripts.index_corpus."
        )


# --- Error handling ---------------------------------------------------------------

# *args / **kwargs collect any positional / keyword arguments and pass them on.
def _call(operation: str, function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run a Pinecone SDK call, turning SDK errors into VectorStoreError.

    Callers then only need to handle one error type, and the message says
    WHAT we were doing ("upsert vectors") plus Pinecone's reason.
    """
    try:
        return function(*args, **kwargs)
    except PineconeError as exc:
        # "from exc" keeps the original SDK error attached for debugging.
        raise VectorStoreError(f"Pinecone failed to {operation}: {_safe_message(exc)}") from exc


def _safe_message(exc: Exception) -> str:
    """Redact the API key from an SDK error message, then shorten it."""
    message = str(exc)
    # Defence in depth: SDK messages shouldn't contain the key, but if one
    # ever did, it must not reach logs or the terminal.
    # Step 14: redact BEFORE truncating; cutting first could split a key at
    # character 300 so the half that remains no longer matches the replace.
    if settings.pinecone_api_key is not None:
        message = message.replace(settings.pinecone_api_key.get_secret_value(), "***")
    return message[:300]
