"""Tests for evidence anchors and the Step 8 structured benchmark.

Synthetic chunks test the matching rules; the committed data files are
checked for consistency (same questions, valid IDs, untouched history).
All offline: the structured corpus test rebuilds chunks from local PDFs only
and is skipped if the PDFs are absent (they are gitignored).
"""

# hashlib: SHA-256 fingerprints prove historical files were not edited.
import hashlib
from pathlib import Path

import pytest

from app.evaluation.evidence import chunk_matches, load_anchors, map_anchors, normalize
from app.evaluation.models import CaseEvidence, EvidenceAnchor, EvidenceAnchorSet
from app.evaluation.runner import DatasetError, check_same_questions, find_unknown_ids, load_dataset
from app.models.document import DocumentChunk, DocumentChunkMetadata

# Path(__file__) = this test file; parents[2] = the repository root.
REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "data" / "eval"
ANCHORS = EVAL_DIR / "evidence_anchors_v1.json"
BASELINE_DATASET = EVAL_DIR / "retrieval_dataset_v1.json"
STRUCTURED_DATASET = EVAL_DIR / "retrieval_dataset_structured_v1.json"
RAW_DIR = REPO_ROOT / "data" / "raw"

# Fingerprints of the Step 6/7 artifacts, recorded before Step 8 started.
# If one of these fails, a historical benchmark or result was modified.
HISTORICAL_SHA256 = {
    "retrieval_dataset_v1.json": "ea2744f9af8226f80a5a745cf7e5c56a190537a446a92e23f801e6f1210168c7",
    "retrieval_dataset_cleaned_v1.json": "68296fe4e8751a4b36851986861ae7c99fae977ceb85d9c1cd67116c0759e794",
    "results/baseline_dense_v1.json": "b1c55c4890ba02dc942cfc6e009aafd2305d77957813ec570b3bf61e7d057a05",
    "results/cleaned_dense_v1.json": "a87d5319589288370a402e60ef2925bb5331544f0465866b8e2a02edb7ed4dbe",
    "results/manual_baseline_check.json": "c971af616596ea811a70a5fee4a3485643153cb366a4557025d5ad8e1db9dd9a",
    "results/manual_cleaned_check.json": "2914755cb6ff96f5982bbd3dbc3dbd69145768a9da79211411e5b5d255a19365",
    # Step 8 artifacts, frozen after the structured-v1 run. Changing evidence
    # or ground truth requires NEW versioned files (evidence-v2, ...), never edits.
    "evidence_anchors_v1.json": "8e4ca9a53cb1426067bc8c9ab882e05d4892a4b7f795a16cccd936ae235e0618",
    "retrieval_dataset_structured_v1.json": "d80760c6f4df47b0d11edcba695123dc4f0a0d5abd286a071d69253f201420f4",
    "results/structured_dense_v1.json": "5a13d8faa3bd318c8b96457b5a15c81a212b45f702dab3d0bcd4142ae13c7a49",
    "results/cleaned_dense_v1_recheck_step8.json": "14dab06a69030ce28368d6b3e4ac532d8bab737cdd0b1f7f8cc8d162b4328edd",
    # Owner's manual re-run of Step 8 (same ranks as structured_dense_v1.json); pinned in Step 9.
    "results/manual_structured_check.json": "1359f9bb455136a0b3abbbf6b472cb3175c584e035cb7631f6ef5fa29404b184",
    # Step 9 artifacts (lexical-only, hybrid RRF, dense sanity re-run), frozen after the runs.
    "results/structured_lexical_v1.json": "07b158c97ecca1fba7fd2e918c4017ae87485fd933afa1e25f594285f38b3e91",
    "results/structured_hybrid_v1.json": "27f82b6ef48d9af58ed4b8a8c3b93448ff7affff5a145cfe2dc7b6029d712d7c",
    "results/structured_dense_v1_recheck_step9.json": "796e9a51234beb1d9f3296bb8d6fa2e63038f10398b64fe6d55658568eb85f96",
    # Owner's manual re-runs of Step 9 (same ranks as the lexical/hybrid files); pinned in Step 10.
    "results/manual_lexical_check.json": "ba04d1b501972159ee2643daab86c84885a6df4d209f3a6b0237bd6957dd62d2",
    "results/manual_hybrid_check.json": "14c1525126a38cef1965dffe43745bcb7d3d816a7b0bd871d9e47352efcd3046",
    # Step 10 artifacts (hybrid control re-run, hybrid + reranker), frozen after the runs.
    "results/structured_hybrid_v1_recheck_step10.json": "22177a4173cddac557f063cff3f14b476875d3c95d20e118e5341b36fcec95d9",
    "results/structured_hybrid_reranked_v1.json": "a4628886b4f48fdf01572738af27e885565e3865e4ac41b51831b5dc31849f8f",
    # Owner's manual re-run of Step 10 (same ranks as the reranked file); pinned in Step 11.
    "results/manual_reranked_check.json": "3754676e697a27b8cff60e07129e33e9540a58b8af7e78d020508f44278b3020",
    # Step 11 generation smoke test (8 real gemini-3.1-flash-lite answers), frozen after the run.
    "generation/step11_smoke_v1.json": "09791c582ed62f1b9ba41d39041260f26bf452cd40772edfeafc569a8d65daa5",
    # Step 12 pre-registered datasets (rubrics + unsupported questions), frozen BEFORE the
    # benchmark run. A defect found later goes into a v2 file, never into these.
    "generation/e2e_dataset_v1.json": "0c34812b9d2f96d3c553d42a326b897608da74a026d4f89263a7d6f384ca807f",
    "generation/unsupported_dataset_v1.json": "7ea6890b4342cdbf236ec1841c8185f0a142f97424b5fc0c8f968b2fe787ffef",
    # Step 12 official run: what the frozen pipeline produced (30 questions). Never edited;
    # human judgments live in e2e_review_v1.json.
    "generation/e2e_raw_v1.json": "891d55663c870c9f0b36d798d439e4765ee9103e5c19c68dc462c28d7966a6ac",
    # Step 12 completed human review (owner decided eval-007 F4-F6 and eval-011 F1) and the
    # report generated from raw + review. Frozen; corrections go into new versioned files.
    "generation/e2e_review_v1.json": "2600495c48976397b6c672a2d57bfe78fb228327617ac4f3a19f4c9cf0cfad65",
    "generation/STEP12_EVALUATION_REPORT.md": "f8561fadc329721a95e6e24c38cb815b1dad8232f4d06ecf34f2dfcc0ec8b5a5",
}


def _chunk(text: str, page: int = 10, page_end: int | None = None, source: str = "doc.pdf",
           index: int = 0, chunking: str = "structured") -> DocumentChunk:
    """A hand-made chunk with just the fields anchor matching looks at."""
    return DocumentChunk(
        text=text,
        metadata=DocumentChunkMetadata(
            source=source, page_number=page, chunk_index=index, chunking=chunking, page_end=page_end
        ),
    )


def _anchor(quote: str = "minimum of 15 characters", page: int = 10, source: str = "doc.pdf") -> EvidenceAnchor:
    return EvidenceAnchor(source=source, page=page, quote=quote)


# --- Matching rules ------------------------------------------------------------------

def test_normalize_collapses_line_breaks_and_spaces() -> None:
    assert normalize("minimum of 15\ncharacters   in  length") == "minimum of 15 characters in length"


def test_chunk_matches_quote_across_line_breaks() -> None:
    # PDF text wraps lines; the quote is written on one line.
    assert chunk_matches(_anchor(), _chunk("be a minimum of 15\ncharacters long"))


@pytest.mark.parametrize(
    "chunk",
    [
        _chunk("be a minimum of 15 characters", source="other.pdf"),  # wrong document
        _chunk("be a minimum of 15 characters", page=11),               # wrong page
        _chunk("be a minimum of eight characters"),                     # quote absent
    ],
)
def test_chunk_does_not_match_wrong_source_page_or_text(chunk: DocumentChunk) -> None:
    assert not chunk_matches(_anchor(), chunk)


def test_multi_page_chunk_matches_anchor_on_any_covered_page() -> None:
    # A structured chunk spanning pages 9-11 covers an anchor printed on page 10.
    assert chunk_matches(_anchor(), _chunk("a minimum of 15 characters", page=9, page_end=11))


def test_recursive_chunk_without_page_end_covers_only_its_page() -> None:
    assert not chunk_matches(_anchor(page=10), _chunk("a minimum of 15 characters", page=9, chunking="recursive"))


def test_map_anchors_collects_every_matching_chunk_once() -> None:
    anchors = EvidenceAnchorSet(
        version="t",
        # Two anchors that both hit chunk 1: the ID must appear only once.
        cases=[CaseEvidence(id="eval-001", evidence=[_anchor(), _anchor("15 characters in length")])],
    )
    chunks = [_chunk("a minimum of 15 characters in length", index=1), _chunk("unrelated text", index=2)]

    assert map_anchors(anchors, chunks) == {"eval-001": ["doc-p10-s1"]}


def test_anchor_matching_no_chunk_is_an_error_not_silently_skipped() -> None:
    anchors = EvidenceAnchorSet(version="t", cases=[CaseEvidence(id="eval-001", evidence=[_anchor()])])

    with pytest.raises(DatasetError, match="no chunk contains anchor"):
        map_anchors(anchors, [_chunk("unrelated text")])


def test_too_short_quote_is_rejected() -> None:
    # A 3-character quote would match chunks by accident.
    with pytest.raises(ValueError):
        EvidenceAnchor(source="doc.pdf", page=1, quote="MFA")


# --- Committed benchmark files ---------------------------------------------------------

def test_committed_anchors_cover_exactly_the_benchmark_questions() -> None:
    anchors = load_anchors(ANCHORS)
    questions = load_dataset(BASELINE_DATASET)

    assert [case.id for case in anchors.cases] == [case.id for case in questions.cases]


def test_structured_benchmark_asks_the_same_25_questions() -> None:
    original = load_dataset(BASELINE_DATASET)
    structured = load_dataset(STRUCTURED_DATASET)

    # Same IDs, question texts and categories, in the same order.
    check_same_questions(original, structured)
    assert len(structured.cases) == 25
    # Same intended evidence documents and review flags as retrieval-v1.
    assert [c.expected_sources for c in structured.cases] == [c.expected_sources for c in original.cases]
    assert [c.needs_review for c in structured.cases] == [c.needs_review for c in original.cases]
    # Its IDs belong to structured-v1 only; the runner enforces this.
    assert structured.namespace == "structured-v1"
    assert all("-s" in vid for case in structured.cases for vid in case.relevant_vector_ids)


@pytest.mark.parametrize("relative_path, expected", sorted(HISTORICAL_SHA256.items()))
def test_historical_benchmarks_and_results_are_unchanged(relative_path: str, expected: str) -> None:
    # read_bytes() hashes the exact file content, byte for byte.
    assert hashlib.sha256((EVAL_DIR / relative_path).read_bytes()).hexdigest() == expected


# skipif: the PDFs are gitignored, so this check only runs where they exist.
@pytest.mark.skipif(not any(RAW_DIR.glob("*.pdf")), reason="source PDFs not available")
def test_structured_ids_exist_and_match_anchors() -> None:
    # Imported here so the PDF-free tests above never load the PDF stack.
    from app.ingestion.cleaner import clean_documents
    from app.ingestion.pdf_loader import load_pdf
    from app.ingestion.structured_chunker import chunk_structured
    from app.vectorstore.pinecone_store import make_vector_id

    pages = clean_documents([page for pdf in sorted(RAW_DIR.glob("*.pdf")) for page in load_pdf(pdf)])
    chunks = chunk_structured(pages)
    structured = load_dataset(STRUCTURED_DATASET)

    assert find_unknown_ids(structured, {make_vector_id(chunk.metadata) for chunk in chunks}) == []
    mapping = map_anchors(load_anchors(ANCHORS), chunks)
    assert {case.id: sorted(case.relevant_vector_ids) for case in structured.cases} == mapping
