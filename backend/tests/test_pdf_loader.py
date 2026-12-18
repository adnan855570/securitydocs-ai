"""Tests for app.ingestion.pdf_loader.

Instead of committing a real PDF, each test builds a tiny PDF on the fly with
PyMuPDF inside pytest's temporary folder (tmp_path). Tests stay fast, need no
external files, and we know exactly what text each page should contain.
"""

from pathlib import Path

import pymupdf
import pytest

from app.ingestion.pdf_loader import load_pdf


def _make_pdf(path: Path, page_texts: list[str]) -> Path:
    """Write a PDF with one page per string; an empty string makes a blank page."""
    # pymupdf.open() with no path creates a new, empty in-memory PDF.
    pdf = pymupdf.open()
    for text in page_texts:
        page = pdf.new_page()
        if text:
            page.insert_text((72, 72), text)  # (x, y) position in points from top-left
    pdf.save(path)
    pdf.close()
    return path


# A fixture: tests receive its return value by naming "sample_pdf" as a parameter.
# tmp_path is a built-in pytest fixture: a fresh temp folder per test.
@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    # Page 2 is blank on purpose, to test skipping and page numbering.
    return _make_pdf(
        tmp_path / "sample.pdf",
        ["Access Control policy", "", "Incident Response plan"],
    )


def test_valid_pdf_returns_one_object_per_text_page(sample_pdf: Path) -> None:
    pages = load_pdf(sample_pdf)

    assert len(pages) == 2  # 3 pages minus 1 blank page


def test_extracted_text_matches_page_content(sample_pdf: Path) -> None:
    pages = load_pdf(sample_pdf)

    assert pages[0].text == "Access Control policy"
    assert pages[1].text == "Incident Response plan"


def test_metadata_has_source_filename_and_pdf_type(sample_pdf: Path) -> None:
    for page in load_pdf(sample_pdf):
        # Filename only, never the full temp path.
        assert page.metadata.source == "sample.pdf"
        assert page.metadata.document_type == "pdf"


def test_page_numbers_start_at_1_and_survive_skipped_pages(sample_pdf: Path) -> None:
    pages = load_pdf(sample_pdf)

    # The blank page 2 is skipped, but the third page must still say "3".
    # If it said 2, every citation after a blank page would point to the wrong page.
    assert [page.metadata.page_number for page in pages] == [1, 3]


def test_pdf_with_no_text_returns_empty_list(tmp_path: Path) -> None:
    blank_pdf = _make_pdf(tmp_path / "blank.pdf", ["", ""])

    assert load_pdf(blank_pdf) == []


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    # pytest.raises: the test passes only if this exact error type is raised.
    with pytest.raises(FileNotFoundError):
        load_pdf(tmp_path / "does_not_exist.pdf")


def test_non_pdf_extension_raises_value_error(tmp_path: Path) -> None:
    text_file = tmp_path / "notes.txt"
    text_file.write_text("not a pdf")

    with pytest.raises(ValueError, match="Expected a .pdf file"):
        load_pdf(text_file)


def test_corrupt_pdf_raises_value_error(tmp_path: Path) -> None:
    # Right extension, wrong contents: the extension check passes,
    # so PyMuPDF itself must reject it.
    fake_pdf = tmp_path / "fake.pdf"
    fake_pdf.write_text("this is plain text pretending to be a PDF")

    with pytest.raises(ValueError, match="Could not open"):
        load_pdf(fake_pdf)
