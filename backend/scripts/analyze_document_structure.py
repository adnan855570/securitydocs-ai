"""Report the document structure the Step 8 chunker detects (offline, no API calls).

For every PDF: load -> clean (Step 7 cleaner) -> detect headings with the SAME
functions the structured chunker uses, then print:
  * how many headings of each kind were found, with examples;
  * "near misses": lines that LOOK like headings but were rejected, so you
    can check that the rules are neither too loose nor too strict.

Run from the backend/ folder:

  python -m scripts.analyze_document_structure
  python -m scripts.analyze_document_structure --source nist-sp-800-53-r5.pdf --examples 10
"""

import argparse
import re
# Counter counts items; defaultdict(list) creates an empty list per new key.
from collections import Counter, defaultdict
from pathlib import Path

from app.ingestion.cleaner import clean_documents
from app.ingestion.pdf_loader import load_pdf
from app.ingestion.structured_chunker import detect_heading, find_units, join_pages

DEFAULT_DATA_DIR = Path("../data/raw")

# Rough "could this be a heading?" shapes, used ONLY to list rejected lines:
# a numbered line, an ID-like line ("AC-2 ..."), or a long ALL-CAPS line.
_CANDIDATE = re.compile(r"\d{1,2}(\.\d{1,2})*\.?(\s+\S.*)?|[A-Z]{2}-\d{1,2}(\s.*)?|[A-Z][A-Z ,()&-]{8,}")


def main() -> None:
    """Analyze every PDF (or one --source) and print the structure report."""
    parser = argparse.ArgumentParser(description="Show detected document structure per PDF.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--source", help="Only this PDF filename")
    parser.add_argument("--examples", type=int, default=4, help="Examples shown per heading kind")
    args = parser.parse_args()

    for pdf_path in sorted(args.data_dir.glob("*.pdf")):
        if args.source and pdf_path.name != args.source:
            continue
        analyze(pdf_path, args.examples)


def analyze(pdf_path: Path, examples: int) -> None:
    """Print heading counts, examples and near misses for one PDF."""
    pages = clean_documents(load_pdf(pdf_path))
    text, _ = join_pages(pages)  # _ = page offsets, not needed here
    lines = text.split("\n")

    # Walk the lines like find_units does, but collect what we see.
    found: defaultdict[str, list[str]] = defaultdict(list)
    rejected: list[str] = []
    context: dict[str, str] = {}
    index = 0
    while index < len(lines):
        heading = detect_heading(lines, index, context)
        if heading is None:
            stripped = lines[index].strip()
            # fullmatch: the WHOLE line must have a heading-like shape.
            if stripped and _CANDIDATE.fullmatch(stripped):
                rejected.append(stripped)
            index += 1
            continue
        found[heading.kind].append(heading.label)
        # Simplified context update: enough for enhancements to know their control.
        if heading.kind in ("section", "control"):
            context = dict(heading.fields)
        index += heading.line_count

    units = find_units(text)
    print(f"\n{'=' * 70}\n{pdf_path.name}: {len(pages)} cleaned pages, {len(units)} structural units")
    for kind, labels in sorted(found.items()):
        print(f"  {kind:<13} {len(labels):>4}  e.g. " + " | ".join(labels[:examples]))
    # most_common(n): the n most frequent rejected lines (repeated table cells first).
    print(f"  near misses (heading-like lines NOT treated as headings): {len(rejected)}")
    for line, count in Counter(rejected).most_common(examples):
        print(f"    {count:>3} x {line[:80]}")


if __name__ == "__main__":
    main()
