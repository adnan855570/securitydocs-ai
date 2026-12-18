"""Find recurring extraction noise in the raw corpus (deterministic, offline).

No API calls, no LLM: it only loads the PDFs with the existing loader and
counts patterns. Its output is EVIDENCE for the cleaner's rules; frequency
alone never decides what is removed (a repeated "Access Control" is real text).

Run from the backend/ folder:

  python -m scripts.analyze_corpus_noise
  python -m scripts.analyze_corpus_noise --top 40 --min-share 0.05
"""

import argparse
import re
# defaultdict creates an empty set the first time a pattern is seen.
from collections import defaultdict
from pathlib import Path

from app.ingestion.pdf_loader import load_pdf
from app.models.document import DocumentPage

DEFAULT_DATA_DIR = Path("../data/raw")

# Digits are replaced by "#" so "Page 12" and "Page 13" count as one pattern.
_DIGITS = re.compile(r"\d+")
# A line that is ONLY a URL (optionally wrapped in punctuation).
_URL_ONLY = re.compile(r"^\W*https?://\S+\W*$")
# A line made only of punctuation/underscores/dashes (drawn rules, artifacts).
_SEPARATOR = re.compile(r"^[\W_]{3,}$")
# A table-of-contents entry: text, a dotted leader, then a page number.
_DOT_LEADER = re.compile(r"\.{4,}\s*\d+\s*$")


def main() -> None:
    """Print repeated lines, URL/separator counts, TOC-like and tiny pages per PDF."""
    parser = argparse.ArgumentParser(description="Analyze recurring noise in the PDF corpus.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--top", type=int, default=25, help="Repeated lines shown per document")
    parser.add_argument("--min-share", type=float, default=0.10, help="Min share of pages a line must appear on")
    args = parser.parse_args()

    # sorted() keeps document order stable between runs.
    for pdf_path in sorted(args.data_dir.glob("*.pdf")):
        analyze_document(load_pdf(pdf_path), args.top, args.min_share)


def analyze_document(pages: list[DocumentPage], top: int, min_share: float) -> None:
    """Report the noise signals for one document."""
    source = pages[0].metadata.source
    print(f"\n{'=' * 70}\n{source}: {len(pages)} pages\n{'=' * 70}")

    # pattern -> set of page numbers it occurs on (a set counts each page once).
    pages_by_pattern: defaultdict[str, set[int]] = defaultdict(set)
    # One real example per pattern, so the report shows actual text.
    example: dict[str, str] = {}
    url_only = separators = 0
    for page in pages:
        for line in _lines(page.text):
            pattern = _DIGITS.sub("#", line)
            pages_by_pattern[pattern].add(page.metadata.page_number)
            example.setdefault(pattern, line)
            # Booleans add as 0/1, counting matching lines.
            url_only += bool(_URL_ONLY.match(line))
            separators += bool(_SEPARATOR.match(line))

    print(f"\nLines repeated on >= {min_share:.0%} of pages (pages | example):")
    threshold = max(2, int(len(pages) * min_share))
    repeated = [(p, len(nums)) for p, nums in pages_by_pattern.items() if len(nums) >= threshold]
    # Most widespread first; key=lambda picks the page count to sort by.
    for pattern, count in sorted(repeated, key=lambda item: -item[1])[:top]:
        print(f"  {count:>4}  {example[pattern][:90]!r}")

    print(f"\nURL-only lines: {url_only}   separator lines: {separators}")

    toc_pages = [p.metadata.page_number for p in pages if _dot_leader_share(p.text) >= 0.5]
    print(f"TOC-like pages (>=50% lines end in '.... N'): {toc_pages}")

    tiny = [(p.metadata.page_number, len(p.text)) for p in pages if len(p.text) < 200]
    print(f"Pages under 200 chars (page, chars): {tiny}")


def _lines(text: str) -> list[str]:
    """Non-blank, stripped lines of a page."""
    return [line.strip() for line in text.splitlines() if line.strip()]


def _dot_leader_share(text: str) -> float:
    """Share of a page's lines that look like TOC entries."""
    lines = _lines(text)
    return sum(bool(_DOT_LEADER.search(line)) for line in lines) / len(lines) if lines else 0.0


if __name__ == "__main__":
    main()
