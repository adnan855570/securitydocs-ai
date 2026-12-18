"""Inspect structured (Step 8) chunks and their statistics (offline, no API calls).

Builds the exact corpus that index_corpus --chunker structured would index:
load -> clean -> chunk_structured. Nothing is embedded or uploaded.

Run from the backend/ folder:

  # Statistics + comparison with the baseline and cleaned chunkings:
  python -m scripts.preview_structured_chunks --stats

  # Chunks of one control (matches the control AND its enhancements):
  python -m scripts.preview_structured_chunks --control-id IA-2
  # Only one enhancement:
  python -m scripts.preview_structured_chunks --control-id "IA-2(1)"
  # A CSF Category, a page of one document, or a text search:
  python -m scripts.preview_structured_chunks --csf-category GV.SC
  python -m scripts.preview_structured_chunks --source nist-sp-800-63b-4.pdf --page 25
  python -m scripts.preview_structured_chunks --contains "phishing-resistant" --limit 5
"""

import argparse
from collections import Counter
from pathlib import Path

from app.ingestion.chunker import chunk_documents
from app.ingestion.cleaner import clean_documents
from app.ingestion.pdf_loader import load_pdf
from app.ingestion.structured_chunker import chunk_structured
from app.models.document import DocumentChunk, DocumentPage
from app.vectorstore.pinecone_store import make_vector_id

DEFAULT_DATA_DIR = Path("../data/raw")

# Chunks shorter than this are reported as "tiny" in the statistics.
TINY_CHUNK_CHARS = 200

# Structural metadata fields reported in the statistics and previews.
STRUCTURE_FIELDS = (
    "section",
    "control_id",
    "control_enhancement",
    "csf_function",
    "csf_category",
)


def main() -> None:
    """Parse filters, build the structured corpus, print stats or matching chunks."""
    parser = argparse.ArgumentParser(description="Preview structure-aware chunks.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--stats", action="store_true", help="Print corpus statistics instead of chunks")
    parser.add_argument("--source", help="Filename, e.g. nist-sp-800-53-r5.pdf")
    parser.add_argument("--page", type=int, help="Chunks whose page range includes this page")
    parser.add_argument("--control-id", help='"IA-2" (control + enhancements) or "IA-2(1)" (one enhancement)')
    parser.add_argument("--csf-category", help="e.g. GV.SC")
    parser.add_argument("--contains", help="Case-insensitive text search")
    parser.add_argument("--limit", type=int, default=20, help="Maximum chunks to print")
    args = parser.parse_args()

    # One list of cleaned pages for all PDFs, sorted for a repeatable order.
    pages = [page for pdf in sorted(args.data_dir.glob("*.pdf")) for page in clean_documents(load_pdf(pdf))]
    chunks = chunk_structured(pages)

    if args.stats:
        print_stats(chunks, pages, args.data_dir)
        return

    matches = [chunk for chunk in chunks if _matches(chunk, args)]
    print(f"{len(matches)} matching chunks (showing up to {args.limit})")
    # Slicing [:limit] keeps at most `limit` items.
    for chunk in matches[: args.limit]:
        print_chunk(chunk)


def _matches(chunk: DocumentChunk, args: argparse.Namespace) -> bool:
    """True if the chunk passes every filter that was given (None = no filter)."""
    meta = chunk.metadata
    # page_end is None only for recursive chunks; "or" falls back to page_number.
    last_page = meta.page_end or meta.page_number
    if args.source and meta.source != args.source:
        return False
    if args.page is not None and not meta.page_number <= args.page <= last_page:
        return False
    if args.control_id:
        # "(" in the filter = an enhancement ID; otherwise match the base control.
        field = meta.control_enhancement if "(" in args.control_id else meta.control_id
        if field != args.control_id:
            return False
    if args.csf_category and meta.csf_category != args.csf_category:
        return False
    if args.contains and args.contains.lower() not in chunk.text.lower():
        return False
    return True


def print_chunk(chunk: DocumentChunk) -> None:
    """Show one chunk: ID, citation pages, structural metadata, size and text."""
    meta = chunk.metadata
    # "159" for a single page, "159-160" when the chunk crosses a page break.
    pages = f"{meta.page_number}" if meta.page_end in (None, meta.page_number) else f"{meta.page_number}-{meta.page_end}"
    # getattr(meta, name) reads a field whose name is stored in a string.
    structure = {field: getattr(meta, field) for field in STRUCTURE_FIELDS if getattr(meta, field) is not None}
    print("\n" + "-" * 78)
    print(f"ID:        {make_vector_id(meta)}")
    print(f"Source:    {meta.source}   pages {pages}")
    print(f"Structure: {structure or '(none detected)'}")
    if meta.section_title:
        print(f"Section:   {meta.section} {meta.section_title}")
    if meta.control_title:
        print(f"Control:   {meta.control_id} {meta.control_title}")
    print(f"Chars:     {len(chunk.text)}")
    print("-" * 78)
    print(chunk.text)


def print_stats(chunks: list[DocumentChunk], pages: list[DocumentPage], data_dir: Path) -> None:
    """Chunk statistics for structured-v1, compared with baseline and cleaned chunkings."""
    lengths = [len(chunk.text) for chunk in chunks]
    ids = [make_vector_id(chunk.metadata) for chunk in chunks]
    # Rebuild the two previous chunkings from the same PDFs for a live comparison.
    raw_pages = [page for pdf in sorted(data_dir.glob("*.pdf")) for page in load_pdf(pdf)]
    baseline_count = len(chunk_documents(raw_pages))
    cleaned_count = len(chunk_documents(pages))

    print("=== structured-v1 chunk statistics ===")
    print(f"Total chunks:        {len(chunks)}  (baseline-v1 {baseline_count}, cleaned-v1 {cleaned_count})")
    # len(set(ids)) == len(ids) only if no two chunks share an ID.
    print(f"Unique vector IDs:   {len(set(ids))}  ({'OK' if len(set(ids)) == len(ids) else 'DUPLICATES!'})")
    print(f"Characters:          avg {sum(lengths) / len(lengths):.0f}, min {min(lengths)}, max {max(lengths)}")
    print(f"Tiny (<{TINY_CHUNK_CHARS} chars):    {sum(length < TINY_CHUNK_CHARS for length in lengths)}")
    multi_page = sum(chunk.metadata.page_end != chunk.metadata.page_number for chunk in chunks)
    print(f"Multi-page chunks:   {multi_page}")
    # any(...) over the fields: does this chunk have at least one structural field?
    with_structure = sum(
        any(getattr(chunk.metadata, field) is not None for field in STRUCTURE_FIELDS) for chunk in chunks
    )
    print(f"With structure:      {with_structure}  (none detected: {len(chunks) - with_structure})")
    for field in STRUCTURE_FIELDS:
        values = [getattr(chunk.metadata, field) for chunk in chunks if getattr(chunk.metadata, field) is not None]
        print(f"  {field:<20} {len(values):>5} chunks, {len(set(values)):>4} distinct values")

    print("\nPer document:")
    per_source = Counter(chunk.metadata.source for chunk in chunks)
    for source, count in sorted(per_source.items()):
        source_lengths = [len(chunk.text) for chunk in chunks if chunk.metadata.source == source]
        print(f"  {source:<40} {count:>5} chunks, avg {sum(source_lengths) / count:.0f} chars")


if __name__ == "__main__":
    main()
