"""Load a PDF file and turn each page into a DocumentPage.

This is the first ingestion stage: raw PDF -> clean page text + metadata.
It deliberately does NOT chunk text; chunking is a separate, later step.
"""

# Standard logging: lets us report skipped pages without print().
import logging
# Regular expressions, used for whitespace cleanup.
import re
# Path = object-oriented file path (exists(), suffix, name, ...).
from pathlib import Path

# PyMuPDF: opens PDFs and extracts each page's text.
import pymupdf

from app.models.document import DocumentMetadata, DocumentPage

# One logger per module; __name__ = "app.ingestion.pdf_loader".
logger = logging.getLogger(__name__)

# Whitespace cleanup patterns, compiled once instead of on every page.
# Trailing spaces/tabs at the end of a line carry no meaning.
_TRAILING_SPACES = re.compile(r"[ \t]+\n")
# 3+ newlines in a row -> 2. Keeps paragraph breaks (useful for chunking later)
# while removing the large gaps PDFs often produce around headers/footers.
_EXCESS_BLANK_LINES = re.compile(r"\n{3,}")


# "str | Path" = accepts either a plain string path or a Path object.
def load_pdf(file_path: str | Path) -> list[DocumentPage]:
    """Extract text from every page of a PDF.

    Returns one DocumentPage per page that contains text. Pages without any
    extractable text are skipped, but their numbering is preserved: if page 2
    is blank, the result contains pages 1 and 3, not 1 and 2.

    Raises:
        FileNotFoundError: the path does not exist.
        ValueError: the path is not a PDF, is corrupt, or is password-protected.
    """
    # Normalize the input to a Path so the rest of the code has one type.
    path = Path(file_path)
    _validate_pdf_path(path)

    try:
        # Open the PDF file (reads its structure, not all text yet).
        pdf = pymupdf.open(path)
    except pymupdf.FileDataError as exc:
        # Re-raise as ValueError with the filename so the caller gets a clear
        # message; "from exc" keeps the original PyMuPDF error for debugging.
        raise ValueError(f"Could not open '{path.name}' as a PDF: {exc}") from exc

    pages: list[DocumentPage] = []

    # "with" guarantees the PDF file handle is closed even if an error is
    # raised halfway through. Unclosed handles keep files locked on Windows.
    with pdf:
        if pdf.needs_pass:
            raise ValueError(f"'{path.name}' is password-protected and cannot be read.")

        # PyMuPDF numbers pages from 0 (like Python lists). Humans, PDF viewers,
        # and citations number them from 1, so we store page_index + 1.
        # enumerate() yields (position, page) pairs.
        for page_index, page in enumerate(pdf):
            # "text" mode = plain text in reading order, then tidy whitespace.
            text = _normalize_whitespace(page.get_text("text"))

            # Blank pages (cover backs, "intentionally left blank", image-only
            # pages) would only add noise to the search index later.
            if not text:
                logger.debug("Skipping page %d of %s: no text", page_index + 1, path.name)
                continue  # skip to the next page

            pages.append(
                DocumentPage(
                    text=text,
                    # source + page_number are what future answers will cite,
                    # and what we'll use to debug "why was this retrieved?".
                    metadata=DocumentMetadata(
                        source=path.name,  # filename only, never the full path
                        page_number=page_index + 1,
                        document_type="pdf",
                    ),
                )
            )

    if not pages:
        # Not an error (the file opened fine), but almost always a scanned PDF
        # made of images. Text extraction can't read those; it needs OCR.
        logger.warning("No extractable text in %s; it may be a scanned PDF.", path.name)

    return pages


def _validate_pdf_path(path: Path) -> None:
    """Fail fast with a clear message before handing the file to PyMuPDF."""
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a file but got a directory: {path}")
    # Cheap first check. A renamed non-PDF still fails later in pymupdf.open().
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file but got '{path.name}'")


def _normalize_whitespace(raw_text: str) -> str:
    """Tidy obvious whitespace noise without changing the actual content.

    We intentionally do NOT join lines or remove single newlines: line breaks
    in standards documents often separate list items and control IDs
    (e.g. "AC-2", "AC-3"), and merging them would corrupt meaning.
    """
    # Windows line endings -> "\n"; non-breaking spaces -> normal spaces.
    text = raw_text.replace("\r\n", "\n").replace("\xa0", " ")  # \xa0 = non-breaking space
    # .sub(replacement, text) replaces every regex match.
    text = _TRAILING_SPACES.sub("\n", text)
    text = _EXCESS_BLANK_LINES.sub("\n\n", text)
    # strip() removes leading/trailing whitespace; "" means the page was blank.
    return text.strip()
