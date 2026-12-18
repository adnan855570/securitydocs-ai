"""Split DocumentPages into smaller DocumentChunks.

This is the BASELINE chunker: plain recursive character splitting, one page
at a time. It is deliberately simple so later strategies (header cleanup,
NIST control-aware splitting, structure-aware chunking) can be measured
against it during evaluation.
"""

# LangChain's splitter: cuts text at the most natural boundary that fits.
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.models.document import DocumentChunk, DocumentChunkMetadata, DocumentPage

# --- Baseline settings: starting points for experiments, NOT proven optimal ---
#
# CHUNK_SIZE: maximum characters per chunk (~150-200 English words).
#   Too small -> a chunk loses its context: "Review accounts every 30 days"
#   without the "AC-2 Account Management" heading above it is ambiguous, and
#   the LLM later gets fragments it can't interpret.
#   Too large -> one chunk mixes several topics, so its embedding becomes a
#   blurry average of all of them; retrieval gets less precise and each
#   retrieved chunk wastes LLM context on irrelevant text.
CHUNK_SIZE = 1000

# CHUNK_OVERLAP: up to this many characters from the end of one chunk are
#   repeated at the start of the next. Without overlap, a sentence or idea cut
#   at a chunk boundary would be split across two chunks and neither would
#   match a query well. Overlap costs some duplicate storage; 20% is a common
#   starting point.
CHUNK_OVERLAP = 200

# Boundaries the splitter tries IN ORDER, from most to least natural:
#   "\n\n" paragraph break -> "\n" line break -> " " word -> "" any character.
# It only falls back to the next separator when a piece is still bigger than
# CHUNK_SIZE, so it avoids cutting mid-word unless a "word" is > CHUNK_SIZE.
# (These match LangChain's defaults; listed explicitly so the choice is visible.)
SEPARATORS = ["\n\n", "\n", " ", ""]


def chunk_documents(
    pages: list[DocumentPage],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """Split each page into chunks, copying the page's metadata onto every chunk.

    Pages are chunked independently (never merged), so every chunk belongs to
    exactly one page and its citation stays simple: "source, page N".

    chunk_size/chunk_overlap are parameters so evaluation experiments can try
    other values without editing this file.
    """
    # Build one splitter, reused for every page.
    # The splitter itself raises ValueError if chunk_overlap > chunk_size.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
    )

    chunks: list[DocumentChunk] = []

    for page in pages:
        # The PDF loader already drops empty pages, but DocumentPage allows
        # whitespace-only text, so guard here rather than trusting every caller.
        if not page.text.strip():
            continue

        # split_text() returns a list of strings; the comprehension drops blank pieces.
        chunk_texts = [text for text in splitter.split_text(page.text) if text.strip()]

        # chunk_index restarts at 0 on every page (see DocumentChunkMetadata).
        for chunk_index, chunk_text in enumerate(chunk_texts):
            chunks.append(
                DocumentChunk(
                    text=chunk_text,
                    # Copy ALL page metadata (source, page_number, document_type)
                    # and add chunk_index. This is what later makes citations,
                    # metadata filtering ("only NIST 800-53"), source attribution
                    # and "why was this chunk retrieved?" debugging possible.
                    # ** unpacks the page metadata dict into keyword arguments.
                    metadata=DocumentChunkMetadata(
                        **page.metadata.model_dump(),
                        chunk_index=chunk_index,
                    ),
                )
            )

    return chunks
