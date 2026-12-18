"""Map chunking-independent evidence anchors to chunk IDs (Step 8).

Steps 6-7 stored ground truth as chunk IDs, which break every time chunk
boundaries move. An anchor instead says WHERE the answer is:

    source = "nist-sp-800-53-r5.pdf", page = 159,
    quote  = "Uniquely identify and authenticate organizational users ..."

For any chunking, a chunk is relevant to a case when it
  1. comes from the anchor's source,
  2. covers the anchor's page (page_number .. page_end), and
  3. contains the quote (after collapsing whitespace).
This uses the corpus only, never retrieval results.
"""

from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from app.evaluation.models import EvidenceAnchor, EvidenceAnchorSet
from app.evaluation.runner import DatasetError
from app.models.document import DocumentChunk
from app.vectorstore.pinecone_store import make_vector_id


def load_anchors(path: Path) -> EvidenceAnchorSet:
    """Read and validate an evidence-anchor JSON file."""
    try:
        return EvidenceAnchorSet.model_validate_json(path.read_text(encoding="utf-8"))
    # A tuple in except catches either error type.
    except (OSError, ValidationError) as exc:
        raise DatasetError(f"Invalid evidence anchors '{path}':\n{exc}") from exc


def normalize(text: str) -> str:
    """Collapse every run of whitespace (spaces, newlines) to one space.

    PDF text wraps lines differently than a quote typed on one line, so
    "minimum of 15\\ncharacters" must still match "minimum of 15 characters".
    """
    # split() with no argument splits on ANY whitespace and drops empty pieces.
    return " ".join(text.split())


def chunk_matches(anchor: EvidenceAnchor, chunk: DocumentChunk) -> bool:
    """True if this chunk holds the anchor's evidence (same source, page, quote)."""
    meta = chunk.metadata
    # Recursive chunks have no page_end: they cover only page_number.
    last_page = meta.page_end or meta.page_number
    return (
        meta.source == anchor.source
        and meta.page_number <= anchor.page <= last_page
        and normalize(anchor.quote) in normalize(chunk.text)
    )


def map_anchors(anchors: EvidenceAnchorSet, chunks: Sequence[DocumentChunk]) -> dict[str, list[str]]:
    """case ID -> sorted relevant vector IDs for this chunking.

    Raises DatasetError if any anchor matches NO chunk: a quote that can't be
    found means a typo or a chunking that lost text, and must be fixed by a
    human, never silently skipped.
    """
    mapping: dict[str, list[str]] = {}
    for case in anchors.cases:
        relevant: set[str] = set()  # a set: overlapping anchors can't add duplicates
        for anchor in case.evidence:
            matched = {make_vector_id(chunk.metadata) for chunk in chunks if chunk_matches(anchor, chunk)}
            if not matched:
                raise DatasetError(f"{case.id}: no chunk contains anchor {anchor.source} p{anchor.page} '{anchor.quote}'")
            # |= adds every element of `matched` to `relevant`.
            relevant |= matched
        mapping[case.id] = sorted(relevant)
    return mapping
