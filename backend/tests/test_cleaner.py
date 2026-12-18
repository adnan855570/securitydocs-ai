"""Tests for app.ingestion.cleaner (offline: synthetic pages, no PDFs, no APIs).

The sample pages copy the real layouts found by scripts/analyze_corpus_noise.py.
"""

import pytest

from app.ingestion.cleaner import clean_documents, clean_page, clean_text, is_toc_page
from app.models.document import DocumentMetadata, DocumentPage

SP53 = "nist-sp-800-53-r5.pdf"
SP63B = "nist-sp-800-63b-4.pdf"
CSF = "nist-csf-2.0.pdf"

# Real 800-53 page-top layout: running header, rule, section label, page, DOI.
SP53_HEADER = (
    "NIST SP 800-53, REV. 5          SECURITY AND PRIVACY CONTROLS FOR INFORMATION SYSTEMS AND ORGANIZATIONS\n"
    "______________________________________________\n"
    "CHAPTER THREE\n"
    "\n"
    " PAGE 19\n"
    "This publication is available free of charge from: https://doi.org/10.6028/NIST.SP.800-53r5\n"
)


def _page(text: str, source: str = SP53, page_number: int = 46) -> DocumentPage:
    """A DocumentPage with the given text and metadata."""
    return DocumentPage(
        text=text,
        metadata=DocumentMetadata(source=source, page_number=page_number, document_type="pdf"),
    )


# --- What is removed ------------------------------------------------------------

def test_repeated_page_header_is_removed() -> None:
    cleaned = clean_text(SP53_HEADER + "AC-2\nACCOUNT MANAGEMENT\nControl:\na. Define types of accounts", SP53)

    # The header block is gone; the page now starts at the real content.
    assert cleaned.startswith("AC-2\nACCOUNT MANAGEMENT")
    assert "PAGE 19" not in cleaned
    assert "available free of charge" not in cleaned


def test_bottom_page_number_footer_is_removed() -> None:
    text = "NIST SP 800-63B-4\nJuly 2025\nPasswords SHALL be at least 15 characters.\n14"

    # 800-63B prints the page number as the LAST line.
    assert clean_text(text, SP63B) == "Passwords SHALL be at least 15 characters."


def test_underscore_separator_is_removed_anywhere() -> None:
    cleaned = clean_text("First paragraph.\n__________\nSecond paragraph.", CSF)

    assert "_" not in cleaned
    assert "First paragraph." in cleaned and "Second paragraph." in cleaned


def test_bare_url_line_is_removed() -> None:
    text = "[SP 800-37] Risk Management Framework, December 2018.\nhttps://doi.org/10.6028/NIST.SP.800-37r2"

    assert clean_text(text, CSF) == "[SP 800-37] Risk Management Framework, December 2018."


def test_two_line_doi_boilerplate_is_removed() -> None:
    # Cover pages split the sentence and the DOI over two lines.
    text = "Karen Scarfone\nThis publication is available free of charge from:\nhttps://doi.org/10.6028/NIST.SP.800-61r3"

    assert clean_text(text, "nist-sp-800-61-r3.pdf") == "Karen Scarfone"


def test_whitespace_is_normalized_but_paragraph_breaks_kept() -> None:
    cleaned = clean_text("\n\nPara one.\n\n\n\n\nPara two.\n\n", CSF)

    # 3+ newlines collapse to one blank line; outer blank lines are trimmed.
    assert cleaned == "Para one.\n\nPara two."


def test_table_of_contents_page_is_dropped() -> None:
    toc = "Table of Contents\n1. Introduction ......... 1\n2. CSF Core ......... 3\n3. Profiles ......... 6"

    assert is_toc_page(toc)
    assert clean_page(_page(toc, CSF, 4)) is None


def test_spaced_dot_leader_toc_is_detected() -> None:
    # 800-63B's TOC uses ". . . ." leaders and puts page numbers on their own line.
    toc = "1. Introduction . . . . . . . . . . .\n1\n1.1.\nNotations . . . . . . . . . .\n2"

    assert is_toc_page(toc)


# --- What is preserved -----------------------------------------------------------

def test_meaningful_heading_matching_a_header_word_is_kept_mid_page() -> None:
    # "REFERENCES" is a running label at the TOP of 800-53 pages, but here it is
    # a real heading after content, so it must survive.
    text = SP53_HEADER + "Related Controls:  AC-3.\nREFERENCES\n[OMB A-130]"

    assert "REFERENCES" in clean_text(text, SP53)


def test_real_chapter_heading_under_running_label_is_kept() -> None:
    # Chapter opening page: running label "CHAPTER THREE", then the real heading.
    cleaned = clean_text(SP53_HEADER + "CHAPTER THREE\nTHE CONTROLS\nSECURITY AND PRIVACY CONTROLS", SP53)

    assert cleaned.startswith("CHAPTER THREE\nTHE CONTROLS")


@pytest.mark.parametrize("short_line", ["AC-2", "RESPOND", "GV.SC-01", "Access Control", "Tier 1:"])
def test_meaningful_short_lines_are_kept(short_line: str) -> None:
    text = f"Some content line.\n{short_line}\nMore content."

    assert short_line in clean_text(text, SP53)


def test_url_inside_prose_is_kept() -> None:
    line = "21 CISA resources for MFA available at: https://www.cisa.gov/mfa."

    assert clean_text(line, "cisa-zero-trust-maturity-model-v2.pdf") == line


def test_quoted_url_in_errata_sentence_is_kept() -> None:
    text = 'Change "https://doi.org/10.6028/NIST.SP.800-53B-draft" to\n“https://doi.org/10.6028/NIST.SP.800-53B”'

    assert "800-53B”" in clean_text(text, SP53)


def test_bare_number_at_bottom_of_800_53_page_is_kept() -> None:
    # In 800-53 a final bare number is an errata page reference, not a footer.
    text = "Control AC-19 Discussion: Change “the organizational network” to\n52"

    assert clean_text(text, SP53).endswith("52")


def test_figure_caption_is_kept() -> None:
    text = "NIST CSWP 29\n5\nFig. 2. CSF Functions\nThe Functions should be addressed concurrently."

    assert clean_text(text, CSF).startswith("Fig. 2. CSF Functions")


def test_unknown_document_only_gets_generic_rules() -> None:
    # "NIST CSWP 29" is a header only for the CSF; elsewhere it is kept.
    assert clean_text("NIST CSWP 29\nBody.", "other.pdf") == "NIST CSWP 29\nBody."


# --- Metadata, immutability, edge cases -------------------------------------------

def test_metadata_source_page_and_type_are_unchanged() -> None:
    page = _page(SP53_HEADER + "AC-2 content", SP53, 46)

    cleaned = clean_page(page)

    assert cleaned is not None
    assert cleaned.metadata == page.metadata
    assert cleaned.metadata.source == SP53
    assert cleaned.metadata.page_number == 46
    assert cleaned.metadata.document_type == "pdf"


def test_page_with_only_boilerplate_becomes_none() -> None:
    # A page with nothing but its header has no content left to index.
    assert clean_page(_page(SP53_HEADER)) is None


def test_clean_documents_cleans_pages_independently_and_drops_empty_ones() -> None:
    pages = [
        _page(SP53_HEADER + "Page one content", page_number=1),
        _page(SP53_HEADER, page_number=2),  # header only -> dropped
        _page(SP53_HEADER + "Page three content", page_number=3),
    ]

    cleaned = clean_documents(pages)

    assert [p.metadata.page_number for p in cleaned] == [1, 3]
    assert [p.text for p in cleaned] == ["Page one content", "Page three content"]


def test_original_page_is_not_mutated() -> None:
    original_text = SP53_HEADER + "AC-2 content"
    page = _page(original_text)

    cleaned = clean_page(page)

    # A new object is returned; the input keeps its raw text.
    assert cleaned is not page
    assert page.text == original_text


def test_empty_input_list_returns_empty_list() -> None:
    assert clean_documents([]) == []
