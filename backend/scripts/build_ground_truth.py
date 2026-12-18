"""Build and validate ground truth from evidence anchors (offline, Step 8).

Anchors (data/eval/evidence_anchors_v1.json) say where each answer is
(source + page + verbatim quote). This tool maps them onto a chunking,
using the corpus only, never retrieval results.

Run from the backend/ folder:

  # 1. Prove the anchors encode the SAME evidence as the historical datasets:
  #    they must reproduce retrieval-v1 (baseline-v1) and retrieval-cleaned-v1.
  python -m scripts.build_ground_truth --verify-history

  # 2. Read every structured chunk the anchors select (human review step):
  python -m scripts.build_ground_truth --show

  # 3. Write the structured benchmark (refuses to overwrite an existing file):
  python -m scripts.build_ground_truth --write ../data/eval/retrieval_dataset_structured_v1.json

  # 4. Validate it: same questions, every ID exists, IDs == anchor mapping:
  python -m scripts.build_ground_truth --check ../data/eval/retrieval_dataset_structured_v1.json
"""

import argparse
from pathlib import Path

from app.evaluation.evidence import load_anchors, map_anchors
from app.evaluation.models import EvaluationDataset, EvidenceAnchorSet
from app.evaluation.runner import DatasetError, check_same_questions, find_unknown_ids, load_dataset
from app.ingestion.chunker import chunk_documents
from app.ingestion.cleaner import clean_documents
from app.ingestion.pdf_loader import load_pdf
from app.ingestion.structured_chunker import chunk_structured
from app.models.document import DocumentChunk, DocumentPage
from app.vectorstore.pinecone_store import make_vector_id

DEFAULT_DATA_DIR = Path("../data/raw")
DEFAULT_ANCHORS = Path("../data/eval/evidence_anchors_v1.json")
BASELINE_DATASET = Path("../data/eval/retrieval_dataset_v1.json")
CLEANED_DATASET = Path("../data/eval/retrieval_dataset_cleaned_v1.json")

STRUCTURED_VERSION = "retrieval-structured-v1"
STRUCTURED_NAMESPACE = "structured-v1"


def main() -> None:
    """Dispatch to one of the four modes (see module docstring)."""
    parser = argparse.ArgumentParser(description="Map evidence anchors to chunk IDs.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--anchors", type=Path, default=DEFAULT_ANCHORS)
    # add_mutually_exclusive_group: argparse allows exactly ONE of these flags.
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-history", action="store_true", help="Reproduce the Step 6/7 datasets")
    mode.add_argument("--show", action="store_true", help="Print structured chunks selected per question")
    mode.add_argument("--write", type=Path, help="Write the structured dataset to this NEW file")
    mode.add_argument("--check", type=Path, help="Validate a structured dataset file")
    args = parser.parse_args()

    try:
        anchors = load_anchors(args.anchors)
        raw_pages = [page for pdf in sorted(args.data_dir.glob("*.pdf")) for page in load_pdf(pdf)]
        cleaned_pages = clean_documents(raw_pages)
        if args.verify_history:
            verify_history(anchors, raw_pages, cleaned_pages)
            return
        structured = chunk_structured(cleaned_pages)
        mapping = map_anchors(anchors, structured)
        if args.show:
            show(mapping, structured)
        elif args.write:
            write(mapping, args.write)
        else:
            check(mapping, args.check, {make_vector_id(chunk.metadata) for chunk in structured})
    except DatasetError as exc:
        raise SystemExit(f"FAILED: {exc}") from exc


def verify_history(
    anchors: EvidenceAnchorSet, raw_pages: list[DocumentPage], cleaned_pages: list[DocumentPage]
) -> None:
    """Compare the anchor mapping with the two verified historical datasets."""
    # (label, chunks of that experiment, its verified dataset)
    experiments = [
        ("baseline-v1", chunk_documents(raw_pages), BASELINE_DATASET),
        ("cleaned-v1", chunk_documents(cleaned_pages), CLEANED_DATASET),
    ]
    all_identical = True
    for label, chunks, dataset_path in experiments:
        mapping = map_anchors(anchors, chunks)
        dataset = load_dataset(dataset_path)
        identical = 0
        for case in dataset.cases:
            expected = sorted(case.relevant_vector_ids)
            if mapping[case.id] == expected:
                identical += 1
                continue
            all_identical = False
            # Set differences show exactly which IDs disagree.
            print(f"  {label} {case.id}: extra {sorted(set(mapping[case.id]) - set(expected))}, "
                  f"missing {sorted(set(expected) - set(mapping[case.id]))}")
        print(f"{label}: anchors reproduce {identical}/{len(dataset.cases)} cases of '{dataset.version}'")
    if not all_identical:
        raise SystemExit("FAILED: anchors do not reproduce the historical ground truth")
    print("OK: evidence anchors encode exactly the verified Step 6/7 evidence.")


def show(mapping: dict[str, list[str]], chunks: list[DocumentChunk]) -> None:
    """Print each question's selected structured chunks so a human can read them."""
    by_id = {make_vector_id(chunk.metadata): chunk for chunk in chunks}
    questions = {case.id: case.question for case in load_dataset(BASELINE_DATASET).cases}
    for case_id, ids in mapping.items():
        print(f"\n{'#' * 78}\n{case_id}: {questions[case_id]}")
        for vector_id in ids:
            meta = by_id[vector_id].metadata
            print(f"--- {vector_id} (pages {meta.page_number}-{meta.page_end})")
            print(by_id[vector_id].text)


def write(mapping: dict[str, list[str]], path: Path) -> None:
    """Write retrieval-structured-v1: v1 questions/categories, anchor-derived IDs."""
    original = load_dataset(BASELINE_DATASET)
    cases = [
        # model_copy(update=...) = a NEW case with only the IDs and notes replaced;
        # question, category, sources and needs_review stay exactly as in v1.
        case.model_copy(update={
            "relevant_vector_ids": mapping[case.id],
            "notes": f"{case.notes} | structured-v1: IDs derived from evidence-v1 anchors "
                     "(scripts/build_ground_truth.py) and read before any structured retrieval run.",
        })
        for case in original.cases
    ]
    dataset = EvaluationDataset(
        version=STRUCTURED_VERSION,
        description=(
            "Step 8 benchmark for the structured-v1 corpus. Same 25 questions, categories and answer "
            "evidence as retrieval-v1; relevant_vector_ids are generated from the chunking-independent "
            "evidence anchors (data/eval/evidence_anchors_v1.json), which reproduce retrieval-v1 and "
            "retrieval-cleaned-v1 exactly. Relevance comes from the corpus, never from retrieval results."
        ),
        namespace=STRUCTURED_NAMESPACE,
        cases=cases,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    # Mode "x": FileExistsError instead of overwriting a historical dataset.
    with path.open("x", encoding="utf-8") as file:
        file.write(dataset.model_dump_json(indent=2))
    total = sum(len(ids) for ids in mapping.values())
    print(f"Wrote {path} ({len(cases)} questions, {total} relevant IDs).")


def check(mapping: dict[str, list[str]], path: Path, structured_ids: set[str]) -> None:
    """Exit with an error unless the dataset is a faithful structured remapping."""
    dataset = load_dataset(path)
    check_same_questions(load_dataset(BASELINE_DATASET), dataset)
    unknown = find_unknown_ids(dataset, structured_ids)
    if unknown:
        raise SystemExit(f"FAILED: IDs not present in the structured corpus: {unknown}")
    # The file must contain exactly what the anchors produce (no hand edits).
    differing = [case.id for case in dataset.cases if sorted(case.relevant_vector_ids) != mapping[case.id]]
    if differing:
        raise SystemExit(f"FAILED: IDs differ from the evidence-anchor mapping for {differing}")
    if dataset.namespace != STRUCTURED_NAMESPACE:
        raise SystemExit(f"FAILED: dataset namespace is '{dataset.namespace}', expected '{STRUCTURED_NAMESPACE}'")
    total = sum(len(case.relevant_vector_ids) for case in dataset.cases)
    print(f"OK: {len(dataset.cases)} questions identical to retrieval-v1; all {total} relevant IDs exist "
          f"among {len(structured_ids)} structured chunks and match the evidence anchors.")


if __name__ == "__main__":
    main()
