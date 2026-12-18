"""Tests for BM25 (app.retrieval.bm25) and lexical retrieval (app.retrieval.lexical).

All offline: a tiny hand-made corpus, no OpenRouter, no Pinecone. One test
rebuilds the real structured corpus from local PDFs and is skipped without them.
"""

import math
import socket
from pathlib import Path

import pytest

from app.models.document import DocumentChunk, DocumentChunkMetadata
from app.retrieval import lexical
from app.retrieval.bm25 import BM25Index
from app.retrieval.lexical import LexicalIndex, retrieve

# Three small "chunks" with known contents (structure metadata included).
TEXTS = [
    "IA-2(1) MULTI-FACTOR AUTHENTICATION TO PRIVILEGED ACCOUNTS\nImplement multi-factor authentication.",
    "AC-2 ACCOUNT MANAGEMENT\nDefine and document the types of accounts allowed.",
    "IA-2 IDENTIFICATION AND AUTHENTICATION\nUniquely identify and authenticate organizational users.",
]


def _chunk(text: str, page: int, control_id: str, enhancement: str | None = None) -> DocumentChunk:
    return DocumentChunk(
        text=text,
        metadata=DocumentChunkMetadata(
            source="nist-sp-800-53-r5.pdf", page_number=page, page_end=page + 1, chunk_index=0,
            chunking="structured", control_id=control_id, control_family=control_id[:2],
            control_enhancement=enhancement,
        ),
    )


# A fixture builds shared test data; tests receive it by naming it as a parameter.
@pytest.fixture
def small_index() -> LexicalIndex:
    return LexicalIndex([
        _chunk(TEXTS[0], page=159, control_id="IA-2", enhancement="IA-2(1)"),
        _chunk(TEXTS[1], page=46, control_id="AC-2"),
        _chunk(TEXTS[2], page=158, control_id="IA-2"),
    ])


# --- BM25 math ----------------------------------------------------------------------

def test_bm25_index_counts_documents_and_term_frequencies() -> None:
    index = BM25Index(["access control access", "audit log"])

    assert index.document_count == 2
    # postings: term -> {document position: term frequency}
    assert index.postings["access"] == {0: 2}
    assert index.document_lengths == [3, 2]
    assert index.average_length == 2.5


def test_bm25_score_matches_the_formula_by_hand() -> None:
    index = BM25Index(["audit log", "access control"], k1=1.2, b=0.75)
    # "audit": N=2, df=1 -> idf = ln(1 + 1.5/1.5) = ln 2; tf=1, len=avg -> norm=1.
    expected = math.log(2) * 1 * 2.2 / (1 + 1.2 * 1)

    assert index.scores("audit") == pytest.approx({0: expected})


def test_rare_terms_weigh_more_than_common_terms() -> None:
    index = BM25Index(["control ia-2(1)", "control x", "control y", "control z"])

    assert index.idf("ia-2(1)") > index.idf("control") > 0  # never negative


def test_documents_without_any_query_term_are_not_scored() -> None:
    index = BM25Index(["audit log", "access control"])

    assert index.scores("audit").keys() == {0}
    assert index.scores("unknownword") == {}


def test_bm25_search_ties_are_broken_by_corpus_order() -> None:
    # Identical documents get identical scores: position decides, every time.
    index = BM25Index(["same text", "same text", "same text"])

    assert [position for position, _ in index.search("text", top_k=3)] == [0, 1, 2]


def test_empty_corpus_is_rejected() -> None:
    with pytest.raises(ValueError):
        BM25Index([])


# --- Lexical retriever --------------------------------------------------------------

def test_exact_enhancement_identifier_ranks_its_chunk_first(small_index: LexicalIndex) -> None:
    results = retrieve("What does IA-2(1) require?", top_k=3, index=small_index)

    assert results[0].vector_id == "nist-sp-800-53-r5-p159-s0"
    # "ia-2(1)" occurs only in the enhancement chunk.
    assert len(results) == 1


def test_control_identifier_matches_its_control(small_index: LexicalIndex) -> None:
    results = retrieve("AC-2 account management", top_k=3, index=small_index)

    assert results[0].control_id == "AC-2"


def test_top_k_limits_results(small_index: LexicalIndex) -> None:
    # "authentication" appears in two chunks; top_k=1 keeps only the best.
    assert len(retrieve("authentication", top_k=1, index=small_index)) == 1
    assert len(retrieve("authentication", top_k=5, index=small_index)) == 2


def test_results_preserve_ids_text_pages_and_structure(small_index: LexicalIndex) -> None:
    result = retrieve("IA-2(1)", top_k=1, index=small_index)[0]

    assert result.text == TEXTS[0]
    assert (result.source, result.page_number, result.page_end) == ("nist-sp-800-53-r5.pdf", 159, 160)
    assert (result.control_id, result.control_enhancement, result.chunking) == ("IA-2", "IA-2(1)", "structured")
    # Diagnostics say where the result came from; score is the BM25 score.
    assert result.retrieval_method == "lexical"
    assert result.lexical_rank == 1
    assert result.lexical_score == result.score > 0
    assert result.dense_rank is None


def test_lexical_results_are_deterministic(small_index: LexicalIndex) -> None:
    first = retrieve("authentication accounts", top_k=3, index=small_index)
    second = retrieve("authentication accounts", top_k=3, index=small_index)

    assert first == second


def test_retrieval_does_not_modify_the_corpus(small_index: LexicalIndex) -> None:
    # deep=True copies nested objects too, giving an independent "before" snapshot.
    before = [chunk.model_copy(deep=True) for chunk in small_index.chunks]

    retrieve("IA-2(1)", top_k=3, index=small_index)

    assert small_index.chunks == before


@pytest.mark.parametrize("query", ["", "   ", "\n"])
def test_blank_query_is_rejected(small_index: LexicalIndex, query: str) -> None:
    with pytest.raises(ValueError, match="empty"):
        retrieve(query, index=small_index)


def test_punctuation_only_query_returns_no_results(small_index: LexicalIndex) -> None:
    # Not blank, but has no searchable token: no lexical evidence at all.
    assert retrieve("?!...", top_k=5, index=small_index) == []


@pytest.mark.parametrize("top_k", [0, 51])
def test_out_of_range_top_k_is_rejected(small_index: LexicalIndex, top_k: int) -> None:
    with pytest.raises(ValueError, match="top_k"):
        retrieve("IA-2", top_k=top_k, index=small_index)


def test_duplicate_vector_ids_are_rejected() -> None:
    chunk = _chunk(TEXTS[0], page=159, control_id="IA-2")

    with pytest.raises(ValueError, match="Duplicate"):
        LexicalIndex([chunk, chunk])


def test_lexical_retrieval_needs_no_network(small_index: LexicalIndex, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_network(*args, **kwargs):
        raise AssertionError("lexical retrieval tried to use the network")

    # Any attempt to open a socket now fails loudly; lexical search must not care.
    monkeypatch.setattr(socket, "socket", no_network)

    assert retrieve("IA-2(1)", top_k=1, index=small_index)


def test_missing_pdfs_give_a_clear_error(tmp_path: Path) -> None:
    # tmp_path: an empty temporary folder created by pytest.
    with pytest.raises(FileNotFoundError, match="No PDFs"):
        lexical.load_structured_chunks(tmp_path)


# --- Real corpus (skipped when the gitignored PDFs are absent) -------------------------

@pytest.mark.skipif(not any(lexical.DATA_DIR.glob("*.pdf")), reason="source PDFs not available")
def test_lexical_index_covers_exactly_the_structured_v1_chunks() -> None:
    # Imported here so PDF-free runs never load the PDF stack.
    from app.ingestion.cleaner import clean_documents
    from app.ingestion.pdf_loader import load_pdf
    from app.ingestion.structured_chunker import chunk_structured
    from app.vectorstore.pinecone_store import make_vector_id

    # Rebuild the corpus exactly as index_corpus --clean --chunker structured did.
    pages = clean_documents([page for pdf in sorted(lexical.DATA_DIR.glob("*.pdf")) for page in load_pdf(pdf)])
    expected = chunk_structured(pages)
    index = lexical.get_structured_index()

    assert len(index.chunks) == 2922  # structured-v1 vector count
    assert index.vector_ids == [make_vector_id(chunk.metadata) for chunk in expected]
    assert [chunk.text for chunk in index.chunks] == [chunk.text for chunk in expected]
