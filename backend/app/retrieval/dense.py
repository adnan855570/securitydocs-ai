"""Baseline dense retrieval: question -> query vector -> Pinecone -> top-K chunks.

"Dense" because both the question and the chunks are represented by dense
embedding vectors, and relevance = how close those vectors are (cosine).
Only the QUESTION is embedded here; the corpus was embedded once at indexing.
"""

# Index = type of a connected Pinecone index handle; Document = one search match.
from pinecone import Document, Index

from app.core.config import settings
# Reuse the SAME embedding client that embedded the corpus.
from app.embeddings.openrouter import embed_text
from app.models.document import RetrievalResult
# Reuse the existing Pinecone connection, validation and search helpers.
from app.vectorstore.pinecone_store import get_default_index, search_documents

# Allowed range for top_k: at least one result, and few enough to stay readable.
MIN_TOP_K = 1
MAX_TOP_K = 50

# Default number of chunks returned per question.
DEFAULT_TOP_K = 5

# Stored fields each match must return. "embedding" is deliberately absent:
# callers need text and citation data, not 1536 floats.
RESULT_FIELDS = ("text", "source", "page_number", "document_type", "chunk_index")

# Stored only on SOME records (Step 8 structured chunks): page range, chunker
# name and detected structure. Baseline/cleaned records simply lack them, so
# a missing value is normal here and just stays None in the result.
OPTIONAL_FIELDS = (
    "chunking",
    "page_end",
    "section",
    "section_title",
    "control_family",
    "control_id",
    "control_title",
    "control_enhancement",
    "csf_function",
    "csf_category",
)

# Metadata stored as numbers; Pinecone returns numbers as floats (2.0).
INTEGER_FIELDS = ("page_number", "chunk_index")


class RetrievalError(Exception):
    """Retrieval produced something unusable (wrong vector size, bad record)."""


def retrieve(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    index: Index | None = None,
    namespace: str | None = None,
) -> list[RetrievalResult]:
    """Retrieve the chunks most semantically similar to a question.

    query: Natural-language question to search for.
    top_k: Maximum number of closest chunks to return (1-50).
    index: Optional already-connected index (tests pass a fake one);
        by default we connect to the configured Pinecone index.
    namespace: Which experiment's vectors to search (e.g. "cleaned-v1");
        None = the configured PINECONE_NAMESPACE ("baseline-v1").
    """
    # Validate BEFORE any external call: a bad request should cost nothing.
    _validate_request(query, top_k)

    # The query must use the same embedding model as the stored chunks:
    # vectors from different models live in different "spaces" and can't be compared.
    query_vector = embed_text(query)

    # A wrong-length vector would be rejected by Pinecone or compared wrongly.
    if len(query_vector) != settings.embedding_dimension:
        raise RetrievalError(
            f"Query embedding has {len(query_vector)} dimensions, "
            f"expected {settings.embedding_dimension}"
        )

    # No index given: use the process-wide handle, connected and validated
    # (dimension/metric) once on first use instead of on every query (Step 13).
    if index is None:
        index = get_default_index()

    # Ask Pinecone for the top_k nearest chunks in the chosen namespace.
    # "or" falls back to the configured namespace when None was passed.
    matches = search_documents(
        index,
        namespace=namespace or settings.pinecone_namespace,
        query_vector=query_vector,
        top_k=top_k,
        # Tuple + tuple = one longer tuple. Requesting extra fields only adds
        # data to each match; it never changes which chunks match or their order.
        fields=RESULT_FIELDS + OPTIONAL_FIELDS,
    )

    # Convert each match to our model, preserving Pinecone's ranking order.
    return [_to_retrieval_result(match) for match in matches]


def _validate_request(query: str, top_k: int) -> None:
    """Reject blank questions and out-of-range top_k values."""
    # strip() removes spaces/newlines, so "   " counts as empty too.
    if not query.strip():
        raise ValueError("Query must not be empty or whitespace-only")
    # Chained comparison: true only if MIN_TOP_K <= top_k <= MAX_TOP_K.
    if not MIN_TOP_K <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be between {MIN_TOP_K} and {MAX_TOP_K}, got {top_k}")


def _to_retrieval_result(match: Document) -> RetrievalResult:
    """Turn one Pinecone match into a RetrievalResult, checking its fields."""
    # A match without the fields we stored means the record is not ours/complete.
    missing = [field for field in RESULT_FIELDS if match.get(field) is None]
    if missing or match.score is None:
        raise RetrievalError(f"Pinecone record '{match.id}' is missing fields: {missing or ['score']}")

    try:
        # Pinecone stores numbers as floats; convert page/chunk back to int.
        # float() first so both 2.0 and "2.0" become 2.
        numbers = {field: int(float(match.get(field))) for field in INTEGER_FIELDS}
        # Dict comprehension with a condition: keep only optional fields this
        # record actually has (structured chunks); baseline records give {}.
        optional = {field: match.get(field) for field in OPTIONAL_FIELDS if match.get(field) is not None}
        # page_end is a number too, so it gets the same float -> int fix.
        if "page_end" in optional:
            optional["page_end"] = int(float(optional["page_end"]))
    except (TypeError, ValueError) as exc:
        raise RetrievalError(f"Pinecone record '{match.id}' has non-numeric page/chunk metadata") from exc

    # Pydantic validates every field again (e.g. page_number >= 1).
    return RetrievalResult(
        vector_id=match.id,
        score=match.score,
        text=match.get("text"),
        source=match.get("source"),
        document_type=match.get("document_type"),
        **numbers,  # page_number=..., chunk_index=...
        **optional,  # page_end=..., control_id=... (only when present)
    )
