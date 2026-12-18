"""Remap benchmark ground truth from baseline chunks to cleaned chunks (offline).

Cleaning changes chunk boundaries, so "nist-sp-800-53-r5-p46-c1" in cleaned-v1
is NOT guaranteed to hold the same text as in baseline-v1. This tool works
only from the corpus itself (never from retrieval results):

  1. Rebuild baseline chunks (load -> chunk) and cleaned chunks (load -> clean -> chunk).
  2. For each verified baseline relevant chunk, list the cleaned chunks on the
     SAME page with the share of its text they contain (pages are chunked
     independently, so evidence can't move to another page).
  3. A human reads those candidates and writes the cleaned dataset.
  4. --check validates the result: same questions, all IDs exist in cleaned-v1.

Run from the backend/ folder:

  python -m scripts.remap_ground_truth
  python -m scripts.remap_ground_truth --check ../data/eval/retrieval_dataset_cleaned_v1.json
"""

import argparse
# SequenceMatcher finds the text blocks two strings have in common.
from difflib import SequenceMatcher
from pathlib import Path

from app.evaluation.models import EvaluationDataset
from app.evaluation.runner import DatasetError, check_same_questions, find_unknown_ids, load_dataset
from app.ingestion.chunker import chunk_documents
from app.ingestion.cleaner import clean_documents, clean_text
from app.ingestion.pdf_loader import load_pdf
from app.models.document import DocumentChunk
from app.vectorstore.pinecone_store import make_vector_id

DEFAULT_DATA_DIR = Path("../data/raw")
DEFAULT_ORIGINAL = Path("../data/eval/retrieval_dataset_v1.json")

# Candidates sharing less than this share of the baseline chunk's text are hidden.
MIN_SHARED = 0.15
# Only common runs this long count as shared text ("the " matches by accident).
MIN_BLOCK_CHARS = 20


def main() -> None:
    """Print remapping candidates, or --check a finished cleaned dataset."""
    parser = argparse.ArgumentParser(description="Remap ground-truth chunk IDs to the cleaned corpus.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--original", type=Path, default=DEFAULT_ORIGINAL)
    parser.add_argument("--check", type=Path, help="Validate this cleaned dataset instead")
    args = parser.parse_args()

    # Both corpora are built from the same raw pages, loaded once.
    raw_pages = [page for pdf in sorted(args.data_dir.glob("*.pdf")) for page in load_pdf(pdf)]
    cleaned = _by_id(chunk_documents(clean_documents(raw_pages)))
    original = load_dataset(args.original)

    if args.check:
        check(original, args.check, set(cleaned))
    else:
        propose(original, _by_id(chunk_documents(raw_pages)), cleaned)


def _by_id(chunks: list[DocumentChunk]) -> dict[str, DocumentChunk]:
    """vector ID -> chunk, using the same ID function as indexing."""
    return {make_vector_id(chunk.metadata): chunk for chunk in chunks}


def propose(
    original: EvaluationDataset,
    baseline: dict[str, DocumentChunk],
    cleaned: dict[str, DocumentChunk],
) -> None:
    """For every verified baseline chunk, show same-page cleaned chunks that contain its text."""
    for case in original.cases:
        print(f"\n{case.id} [{case.category}] {case.question}")
        for old_id in case.relevant_vector_ids:
            old = baseline[old_id]
            # Compare against the baseline text WITHOUT its header noise, so the
            # share reflects content, not boilerplate the cleaner removed.
            old_text = clean_text(old.text, old.metadata.source)
            print(f"  baseline {old_id}: {_preview(old_text)}")
            for new_id, chunk in cleaned.items():
                # Walrus (:=) computes the share once and keeps it for printing.
                if _same_page(chunk, old) and (share := _shared(old_text, chunk.text)) >= MIN_SHARED:
                    print(f"    -> {new_id}  shares {share:.0%}: {_preview(chunk.text)}")


def _same_page(a: DocumentChunk, b: DocumentChunk) -> bool:
    """Both chunks come from the same page of the same document."""
    return (a.metadata.source, a.metadata.page_number) == (b.metadata.source, b.metadata.page_number)


def _shared(old_text: str, new_text: str) -> float:
    """Share of old_text's characters that also appear (in order) in new_text."""
    # autojunk=False: don't ignore frequent characters (would undercount on long texts).
    blocks = SequenceMatcher(None, old_text, new_text, autojunk=False).get_matching_blocks()
    return sum(block.size for block in blocks if block.size >= MIN_BLOCK_CHARS) / max(len(old_text), 1)


def _preview(text: str, chars: int = 110) -> str:
    """One-line start of a chunk."""
    return " ".join(text.split())[:chars]


def check(original: EvaluationDataset, cleaned_path: Path, cleaned_ids: set[str]) -> None:
    """Exit with an error unless the cleaned dataset is a valid remapping."""
    try:
        remapped = load_dataset(cleaned_path)
        check_same_questions(original, remapped)
    except DatasetError as exc:
        raise SystemExit(f"FAILED: {exc}") from exc

    unknown = find_unknown_ids(remapped, cleaned_ids)
    if unknown:
        raise SystemExit(f"FAILED: IDs not present in the cleaned corpus: {unknown}")
    total = sum(len(case.relevant_vector_ids) for case in remapped.cases)
    print(f"OK: {len(remapped.cases)} questions identical to '{original.version}'; "
          f"all {total} relevant IDs exist among {len(cleaned_ids)} cleaned chunks.")


if __name__ == "__main__":
    main()
