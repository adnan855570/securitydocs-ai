"""Tests for app.ingestion.chunker.

These build DocumentPage objects directly (no PDF needed), so each test
controls exactly how long each page is and what metadata it carries.
"""

import pytest

from app.ingestion.chunker import chunk_documents
from app.models.document import DocumentMetadata, DocumentPage


def _page(text: str, page_number: int = 1, source: str = "nist-test.pdf") -> DocumentPage:
    """Build a DocumentPage directly, skipping PDF loading."""
    return DocumentPage(
        text=text,
        metadata=DocumentMetadata(source=source, page_number=page_number, document_type="pdf"),
    )


# ~3,000 characters of distinct, numbered words. Distinct words let us check
# overlap precisely; spaces give the splitter natural word boundaries.
# {number:04d} pads with zeros: 7 -> "0007", so every word has the same length.
LONG_TEXT = " ".join(f"word{number:04d}" for number in range(330))


def test_short_page_produces_one_chunk() -> None:
    chunks = chunk_documents([_page("AC-2 Account Management. Manage system accounts.")])

    assert len(chunks) == 1
    assert chunks[0].text == "AC-2 Account Management. Manage system accounts."


def test_long_page_produces_multiple_chunks_within_size_limit() -> None:
    chunks = chunk_documents([_page(LONG_TEXT)], chunk_size=1000, chunk_overlap=200)

    assert len(chunks) > 1
    # all(...) is True only if the condition holds for every chunk.
    assert all(len(chunk.text) <= 1000 for chunk in chunks)


def test_every_chunk_has_non_empty_text() -> None:
    chunks = chunk_documents([_page(LONG_TEXT), _page("Short page.", page_number=2)])

    assert all(chunk.text.strip() for chunk in chunks)


def test_consecutive_chunks_overlap() -> None:
    chunks = chunk_documents([_page(LONG_TEXT)], chunk_size=1000, chunk_overlap=200)

    # The last word of chunk 0 should reappear at the start of chunk 1,
    # because overlap repeats the end of one chunk at the start of the next.
    last_word_of_first_chunk = chunks[0].text.split()[-1]
    assert last_word_of_first_chunk in chunks[1].text.split()


def test_metadata_is_preserved_from_parent_page() -> None:
    chunks = chunk_documents([_page(LONG_TEXT, page_number=125, source="nist-sp-800-53-r5.pdf")])

    for chunk in chunks:
        assert chunk.metadata.source == "nist-sp-800-53-r5.pdf"
        assert chunk.metadata.page_number == 125
        assert chunk.metadata.document_type == "pdf"


def test_chunk_index_is_zero_based_and_sequential() -> None:
    chunks = chunk_documents([_page(LONG_TEXT)])

    assert [chunk.metadata.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_multiple_pages_keep_their_own_page_numbers_and_indexes() -> None:
    pages = [_page(LONG_TEXT, page_number=1), _page("Short page three.", page_number=3)]

    chunks = chunk_documents(pages)

    page_1_chunks = [c for c in chunks if c.metadata.page_number == 1]
    page_3_chunks = [c for c in chunks if c.metadata.page_number == 3]
    # Every chunk belongs to one of the input pages; nothing is merged across pages.
    assert len(page_1_chunks) + len(page_3_chunks) == len(chunks)
    assert len(page_1_chunks) > 1
    # chunk_index restarts at 0 on each new page.
    assert page_3_chunks[0].metadata.chunk_index == 0
    assert page_3_chunks[0].text == "Short page three."


def test_whitespace_only_page_creates_no_chunks() -> None:
    # DocumentPage allows "   \n  " (length >= 1), so the chunker must handle it.
    chunks = chunk_documents([_page("   \n\n  \t "), _page("Real text.", page_number=2)])

    assert len(chunks) == 1
    assert chunks[0].metadata.page_number == 2


def test_empty_input_returns_empty_list() -> None:
    assert chunk_documents([]) == []


def test_overlap_larger_than_size_is_rejected() -> None:
    # Overlap >= size would make no progress; LangChain rejects it up front.
    # pytest.raises: the test passes only if the block raises ValueError.
    with pytest.raises(ValueError):
        chunk_documents([_page("text")], chunk_size=100, chunk_overlap=200)
