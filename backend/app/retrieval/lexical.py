"""Lexical (BM25) retrieval over the structured-v1 corpus (Step 9).

    PDFs -> clean -> chunk_structured   (the SAME pipeline that built structured-v1)
         -> BM25Index over chunk text   (prefix line included, exactly as embedded)
    query -> same tokenizer -> BM25 scores -> top-K RetrievalResults

No API calls: this works fully offline. The index is rebuilt in memory on
first use (~6 s for 2,922 chunks) and cached for the rest of the process.
Nothing is serialized: a cache file could silently go stale if the chunker
changed, while a rebuild always reflects the current code.

Results use the same vector IDs (make_vector_id) and metadata as the Pinecone
records, so a lexical hit and a dense hit on one chunk are the same object.
"""

# lru_cache: remembers a function's return value, so the corpus is built once.
from functools import lru_cache
from pathlib import Path

from app.ingestion.cleaner import clean_documents
# check_corpus: refuses a data/raw folder with missing or altered PDFs (Step 15A.1).
from app.ingestion.corpus_manifest import check_corpus
from app.ingestion.pdf_loader import load_pdf
from app.ingestion.structured_chunker import chunk_structured
from app.models.document import DocumentChunk, RetrievalResult
from app.retrieval.bm25 import BM25Index
# Same top_k limits as dense retrieval, so both retrievers accept the same requests.
from app.retrieval.dense import DEFAULT_TOP_K, MAX_TOP_K, MIN_TOP_K
from app.vectorstore.pinecone_store import make_vector_id

# The dense namespace that holds the SAME chunks as this lexical index.
STRUCTURED_NAMESPACE = "structured-v1"

# backend/app/retrieval/lexical.py -> parents[3] = repository root.
# Resolved from this file, so it works no matter where Python is started.
DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "raw"


class LexicalIndex:
    """BM25 index plus the chunks it was built from (positions line up)."""

    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks
        # Position i in the BM25 index is chunks[i]: build from the same list.
        self.bm25 = BM25Index([chunk.text for chunk in chunks])
        # The Pinecone vector ID of each chunk, in the same order.
        self.vector_ids = [make_vector_id(chunk.metadata) for chunk in chunks]
        # Two chunks with one ID would make results ambiguous; IDs are unique by design.
        if len(set(self.vector_ids)) != len(self.vector_ids):
            raise ValueError("Duplicate vector IDs in the lexical corpus")


def load_structured_chunks(data_dir: Path = DATA_DIR) -> list[DocumentChunk]:
    """Rebuild the structured-v1 chunks from the local PDFs (offline).

    Same order of operations as `index_corpus --clean --chunker structured`.
    Accepts ANY set of PDFs, so tests and experiments can use a subset; the
    production index goes through get_structured_index, which requires all five.
    """
    # sorted() gives a stable file order, so positions (and ties) are repeatable.
    pdf_paths = sorted(data_dir.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDFs found in {data_dir}; the lexical index needs the source corpus")
    # Nested comprehension: every page of every PDF, in order.
    pages = [page for path in pdf_paths for page in load_pdf(path)]
    return chunk_structured(clean_documents(pages))


# maxsize=1: only one corpus exists, so keep just that one result.
@lru_cache(maxsize=1)
def get_structured_index() -> LexicalIndex:
    """The lexical index for structured-v1, built on first call and then reused.

    Raises CorpusError if a source PDF is missing or altered. A smaller index
    would otherwise be built without any warning (Step 15A.1). lru_cache does not
    remember exceptions, so the next call checks again.
    """
    check_corpus(DATA_DIR)
    return LexicalIndex(load_structured_chunks())


def retrieve(query: str, top_k: int = DEFAULT_TOP_K, index: LexicalIndex | None = None) -> list[RetrievalResult]:
    """Retrieve the chunks with the highest BM25 score for a question.

    query: Question to search for; must not be blank.
    top_k: Maximum number of results (1-50, same limits as dense retrieval).
    index: Optional prebuilt index (tests pass a tiny one);
        None = the structured-v1 corpus index.

    May return fewer than top_k results (even []): only chunks that share
    at least one token with the query have lexical evidence.
    """
    _validate_request(query, top_k)
    if index is None:
        index = get_structured_index()

    results = []
    # enumerate(..., start=1) gives each hit its human rank: 1, 2, 3...
    for rank, (position, score) in enumerate(index.bm25.search(query, top_k), start=1):
        chunk = index.chunks[position]
        results.append(
            RetrievalResult(
                # model_dump() copies every metadata field into a new dict
                # (source, pages, control_id, ...), so the chunk is not modified.
                **chunk.metadata.model_dump(),
                vector_id=index.vector_ids[position],
                text=chunk.text,
                score=score,
                retrieval_method="lexical",
                lexical_rank=rank,
                lexical_score=score,
            )
        )
    return results


def _validate_request(query: str, top_k: int) -> None:
    """Reject blank questions and out-of-range top_k (same rules as dense)."""
    if not query.strip():
        raise ValueError("Query must not be empty or whitespace-only")
    if not MIN_TOP_K <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be between {MIN_TOP_K} and {MAX_TOP_K}, got {top_k}")
