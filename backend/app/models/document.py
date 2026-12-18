"""Data shapes for documents produced by the ingestion pipeline.

Every loader (PDF today, maybe HTML/DOCX later) returns these same objects,
so the next pipeline stages (chunking, embedding, retrieval) only need to
understand ONE format, no matter where the text originally came from.
"""

# Literal["a", "b"] = a type that only accepts these exact strings.
from typing import Literal

# BaseModel: base class that validates data when an object is created.
# Field: attaches validation rules (min_length, ge, ...) to a model field.
from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    """Where a piece of text came from.

    This metadata travels with the text through every later stage. When the
    assistant answers a question, these fields are what let it cite
    "NIST SP 800-53, page 42" instead of an untraceable blob of text.
    """

    # Filename only (e.g. "nist-sp-800-53.pdf"), not the full path, so citations
    # don't leak local folder names like "C:\Users\...".
    source: str = Field(min_length=1)

    # Human-readable page number, starting at 1 to match what a PDF viewer shows.
    # ge=1 rejects 0 or negative numbers, which would mean an off-by-one bug.
    page_number: int = Field(ge=1)

    # Lets later stages filter or treat sources differently (pdf, html, ...).
    # A plain default value: callers may omit it.
    document_type: str = "pdf"


class DocumentPage(BaseModel):
    """One page of extracted text plus its metadata.

    For now: ONE PDF page = ONE DocumentPage. Splitting pages into smaller
    chunks is a separate step that will consume these objects.
    """

    # min_length=1: empty pages are skipped by the loader, so an empty string
    # here would mean a bug, and we want it to fail loudly.
    text: str = Field(min_length=1)
    # A nested model: Pydantic validates the inner DocumentMetadata too.
    metadata: DocumentMetadata


# (DocumentMetadata) = inheritance: this class gets all parent fields too.
class DocumentChunkMetadata(DocumentMetadata):
    """Page metadata plus the chunk's position on that page.

    Inheriting from DocumentMetadata means every chunk automatically carries
    source, page_number and document_type, and any field added to page
    metadata later (e.g. document_title) flows into chunks for free.
    Chunk-specific fields such as section or heading can be added here later.
    """

    # Zero-based position of this chunk within its page: the first chunk on
    # a page is 0, like Python list indexes. It resets to 0 on every page, so
    # (source, page_number, chunk_index) uniquely identifies a chunk.
    # Structured chunks (Step 8) may span pages: for them page_number is the
    # page where the chunk STARTS and chunk_index counts chunks starting there.
    chunk_index: int = Field(ge=0)

    # Which chunker produced this chunk. It decides the vector ID format
    # ("-c<n>" recursive, "-s<n>" structured), so IDs from the two strategies
    # can never be confused. The default keeps baseline/cleaned chunks valid.
    chunking: Literal["recursive", "structured"] = "recursive"

    # --- Optional structural metadata (Step 8, structured chunks only) -------
    # Every field defaults to None, so a baseline chunk without structure still
    # validates. A field is only filled when the chunker DETECTED it in the text;
    # nothing here is guessed.

    # Last page this chunk's text comes from. None = single-page (recursive) chunk.
    # A citation for a structured chunk is "pages page_number-page_end".
    page_end: int | None = Field(default=None, ge=1)

    # Nearest numbered/lettered section, e.g. "3.1.1.2", "Appendix A", "CHAPTER THREE".
    section: str | None = None
    # That section's printed title, e.g. "Password Verifiers".
    section_title: str | None = None

    # NIST SP 800-53 controls: family code ("IA"), control ("IA-2"), its title,
    # and the control enhancement ("IA-2(1)") when the chunk is inside one.
    control_family: str | None = None
    control_id: str | None = None
    control_title: str | None = None
    control_enhancement: str | None = None

    # NIST CSF 2.0 Core: Function ("GOVERN (GV)") and Category ("GV.SC").
    csf_function: str | None = None
    csf_category: str | None = None


class DocumentChunk(BaseModel):
    """A small piece of one page: the unit that will be embedded and retrieved.

    Pages are too long to embed and search precisely, so the chunker splits
    each DocumentPage into several DocumentChunks.
    """

    text: str = Field(min_length=1)
    metadata: DocumentChunkMetadata


class EmbeddedChunk(BaseModel):
    """A DocumentChunk plus its embedding vector.

    Keeping text, metadata and vector together means a similarity match can
    always be traced back to its exact source, page and chunk. This is the
    shape a vector database record will be built from in a later step.
    """

    text: str = Field(min_length=1)
    metadata: DocumentChunkMetadata
    # list[float] = the vector; min_length=1 rejects an empty vector.
    embedding: list[float] = Field(min_length=1)


# Inherits source, page_number, document_type and chunk_index (with their
# validation rules) from DocumentChunkMetadata, then adds search-only fields.
class RetrievalResult(DocumentChunkMetadata):
    """One chunk returned by a search: its text, citation fields and score.

    Deliberately has NO embedding field: callers need evidence, not 1536 floats.
    """

    # Pinecone record ID, e.g. "nist-sp-800-63b-4-p36-c1" (same as at indexing).
    vector_id: str = Field(min_length=1)

    # The chunk text that matched; this is the evidence a later step will read.
    text: str = Field(min_length=1)

    # Ranking score of the retriever that produced this result; higher = better.
    # Dense: cosine similarity. Lexical: BM25 score. Hybrid: RRF fusion score.
    # Reranked: the reranker's relevance score (Step 10).
    # Scores of different retrievers are on different scales: never compare them.
    # It is a relative ranking signal, NOT a probability of being correct.
    score: float

    # --- Optional diagnostics (Steps 9-10) ---------------------------------
    # Default None, so dense results (which don't set them) are unchanged.
    # They explain WHY a hybrid or reranked result landed where it did.

    # Which retriever produced the result (dense leaves None).
    retrieval_method: Literal["dense", "lexical", "hybrid", "reranked"] | None = None
    # 1-based rank and raw score in each input list (None = not in that list).
    dense_rank: int | None = Field(default=None, ge=1)
    dense_score: float | None = None
    lexical_rank: int | None = Field(default=None, ge=1)
    lexical_score: float | None = None
    # Step 10: the chunk's position and RRF score in the hybrid list BEFORE
    # reranking. Kept so we can see how far the reranker moved each chunk.
    hybrid_rank: int | None = Field(default=None, ge=1)
    hybrid_score: float | None = None
