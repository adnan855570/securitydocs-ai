"""Show what the cleaner removes: corpus statistics and BEFORE/AFTER pages.

Offline: no API calls. Run from the backend/ folder:

  python -m scripts.preview_cleaning                 # statistics + removed-line summary
  python -m scripts.preview_cleaning --examples      # + representative BEFORE/AFTER pages
  python -m scripts.preview_cleaning --source nist-csf-2.0.pdf --page 8
"""

import argparse
import re
from collections import Counter
from pathlib import Path

from app.ingestion.chunker import chunk_documents
from app.ingestion.cleaner import clean_documents
from app.ingestion.pdf_loader import load_pdf
from app.models.document import DocumentPage

DEFAULT_DATA_DIR = Path("../data/raw")

# One typical page per document (header + body), plus a TOC page and a
# bottom-page-number page. Chosen for their layout, not for any benchmark answer.
EXAMPLE_PAGES = [
    ("nist-sp-800-53-r5.pdf", 60),
    ("nist-csf-2.0.pdf", 10),
    ("nist-sp-800-61-r3.pdf", 16),
    ("nist-sp-800-63b-4.pdf", 40),
    ("cisa-zero-trust-maturity-model-v2.pdf", 18),
    ("nist-sp-800-61-r3.pdf", 8),
]

# Removed lines are grouped with digits replaced, so "PAGE 19"/"PAGE 20" are one row.
_DIGITS = re.compile(r"\d+")
RULE = "-" * 60


def main() -> None:
    """Print statistics, the removed-line summary and optional BEFORE/AFTER pages."""
    parser = argparse.ArgumentParser(description="Preview corpus cleaning.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--examples", action="store_true", help="Show representative BEFORE/AFTER pages")
    parser.add_argument("--source", help="PDF filename for a single BEFORE/AFTER page")
    parser.add_argument("--page", type=int, help="Page number for --source")
    args = parser.parse_args()

    # filename -> raw pages, loaded once and reused by every section below.
    raw = {path.name: load_pdf(path) for path in sorted(args.data_dir.glob("*.pdf"))}

    if args.source:
        print_before_after(raw[args.source], args.page)
        return

    print_statistics(raw)
    print_removed_lines(raw)
    if args.examples:
        for source, page_number in EXAMPLE_PAGES:
            print_before_after(raw[source], page_number)


def print_statistics(raw: dict[str, list[DocumentPage]]) -> None:
    """Per-document and total page/character/chunk counts before vs after."""
    header = f"{'Document':<40}{'Pages':>11}{'Chars before':>14}{'Chars after':>13}{'Removed':>9}{'Chunks':>13}"
    print(header)
    totals = Counter()
    for source, pages in raw.items():
        cleaned = clean_documents(pages)
        row = Counter(
            pages=len(pages),
            pages_after=len(cleaned),
            chars=sum(len(p.text) for p in pages),
            chars_after=sum(len(p.text) for p in cleaned),
            chunks=len(chunk_documents(pages)),
            chunks_after=len(chunk_documents(cleaned)),
        )
        totals += row  # Counter addition sums every field
        _print_row(source, row)
    _print_row("TOTAL", totals)
    print("(Pages = before -> after; dropped pages were TOC pages or became empty.)\n")


def _print_row(name: str, row: Counter) -> None:
    """One formatted statistics line."""
    removed = 1 - row["chars_after"] / row["chars"]
    pages = f"{row['pages']}->{row['pages_after']}"
    chunks = f"{row['chunks']}->{row['chunks_after']}"
    print(f"{name:<40}{pages:>11}{row['chars']:>14,}{row['chars_after']:>13,}{removed:>9.1%}{chunks:>13}")


def print_removed_lines(raw: dict[str, list[DocumentPage]], top: int = 15) -> None:
    """List the most frequent removed lines per document (the audit trail)."""
    for source, pages in raw.items():
        # page_number -> cleaned page, to compare line by line.
        cleaned = {p.metadata.page_number: p for p in clean_documents(pages)}
        removed: Counter[str] = Counter()
        dropped: list[int] = []
        for page in pages:
            after = cleaned.get(page.metadata.page_number)
            # Whole dropped pages (TOC) are listed separately, not line by line.
            if after is None:
                dropped.append(page.metadata.page_number)
                continue
            # Counter subtraction = lines present before but missing after.
            gone = _line_counts(page.text) - _line_counts(after.text)
            removed.update(_DIGITS.sub("#", line)[:80] for line in gone.elements())
        print(f"{source}: dropped pages {dropped}")
        print(f"Lines removed from kept pages: {sum(removed.values())} ({len(removed)} distinct patterns):")
        for line, count in removed.most_common(top):
            print(f"  {count:>5}  {line!r}")
        print()


def _line_counts(text: str) -> Counter[str]:
    """How often each non-blank stripped line occurs in a text."""
    return Counter(line.strip() for line in text.split("\n") if line.strip())


def print_before_after(pages: list[DocumentPage], page_number: int) -> None:
    """Print one page's raw text and its cleaned text."""
    # next(..., None): the first matching page, or None if it doesn't exist.
    page = next((p for p in pages if p.metadata.page_number == page_number), None)
    if page is None:
        print(f"Page {page_number} has no extracted text.")
        return
    after = clean_documents([page])
    print(f"\n{page.metadata.source} - page {page_number}\n\nBEFORE:\n{RULE}\n{page.text}\n{RULE}")
    print(f"\nAFTER:\n{RULE}\n{after[0].text if after else '(page dropped)'}\n{RULE}")


if __name__ == "__main__":
    main()
