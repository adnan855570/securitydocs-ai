"""Tests for app.ingestion.structured_chunker (Step 8).

Every test builds small DocumentPage objects by hand, shaped like the real
corpus text (SP 800-53 controls, CSF Core lines, numbered sections), so each
rule is tested in isolation and nothing needs a PDF or a network.
"""

import pytest

from app.ingestion.structured_chunker import (
    DOCUMENT_TITLES,
    MIN_UNIT_BODY_CHARS,
    chunk_structured,
    find_units,
    looks_like_title,
)
from app.models.document import DocumentMetadata, DocumentPage
from app.vectorstore.pinecone_store import make_vector_id

SP_800_53 = "nist-sp-800-53-r5.pdf"
CSF = "nist-csf-2.0.pdf"


def _page(text: str, page_number: int = 1, source: str = SP_800_53) -> DocumentPage:
    """Build a DocumentPage directly, skipping PDF loading."""
    return DocumentPage(text=text, metadata=DocumentMetadata(source=source, page_number=page_number))


# A miniature SP 800-53 page in the real layout: ID line, ALL-CAPS title,
# blank line, "Control:" body, then a control enhancement.
IA_2_PAGE = """IA-2
IDENTIFICATION AND AUTHENTICATION (ORGANIZATIONAL USERS)

Control:  Uniquely identify and authenticate organizational users and associate that unique
identification with processes acting on behalf of those users.
Discussion:  Organizations can satisfy the identification and authentication requirements.
Related Controls:  AC-2, AC-3.
Control Enhancements:
(1) IDENTIFICATION AND AUTHENTICATION (ORGANIZATIONAL USERS) | MULTI-FACTOR
AUTHENTICATION TO PRIVILEGED ACCOUNTS
Implement multi-factor authentication for access to privileged accounts.
Discussion:  Multi-factor authentication requires the use of two or more different factors to
achieve authentication, such as something you know or something you have, and more text."""


# --- Heading detection and grouping -------------------------------------------

def test_control_heading_stays_with_its_requirement_body() -> None:
    # The Step 7 failure: the IA-2 heading was alone in one chunk and its
    # "Control:" statement in the next. Here they must share one chunk.
    chunks = chunk_structured([_page(IA_2_PAGE)])

    first = chunks[0]
    assert "IA-2 IDENTIFICATION AND AUTHENTICATION (ORGANIZATIONAL USERS)" in first.text
    assert "Uniquely identify and authenticate organizational users" in first.text


def test_control_id_family_and_title_are_extracted() -> None:
    meta = chunk_structured([_page(IA_2_PAGE)])[0].metadata

    assert meta.control_id == "IA-2"
    assert meta.control_family == "IA"
    assert meta.control_title == "IDENTIFICATION AND AUTHENTICATION (ORGANIZATIONAL USERS)"
    assert meta.control_enhancement is None  # the base control, not an enhancement


def test_control_with_title_on_same_line_is_detected() -> None:
    # Some controls print "AC-10 CONCURRENT SESSION CONTROL" on one line.
    text = "AC-10 CONCURRENT SESSION CONTROL\nControl:  Limit the number of concurrent sessions for each account."

    meta = chunk_structured([_page(text)])[0].metadata

    assert (meta.control_id, meta.control_title) == ("AC-10", "CONCURRENT SESSION CONTROL")


def test_enhancement_gets_its_own_unit_with_parent_control_context() -> None:
    chunks = chunk_structured([_page(IA_2_PAGE)])

    # next(...) finds the first chunk inside the enhancement.
    enhancement = next(chunk for chunk in chunks if chunk.metadata.control_enhancement)
    assert enhancement.metadata.control_enhancement == "IA-2(1)"
    # The enhancement still belongs to its parent control.
    assert enhancement.metadata.control_id == "IA-2"
    # Its prefix names the enhancement ID, which the PDF heading never prints.
    assert "IA-2(1)" in enhancement.text.split("\n")[0]
    assert "Implement multi-factor authentication for access to privileged accounts." in enhancement.text


def test_bare_control_id_without_control_body_is_not_a_heading() -> None:
    # Appendix summary tables list "AC-2" on its own line with mixed-case titles
    # and no "Control:" line. That must NOT start a control unit (malformed input).
    text = "Appendix table\nAC-2\nAccount Management\nAC-3\nAccess Enforcement"

    chunks = chunk_structured([_page(text)])

    assert all(chunk.metadata.control_id is None for chunk in chunks)


def test_enhancement_outside_a_control_is_not_a_heading() -> None:
    # Without a current control there is no ID to build "XX-n(1)" from.
    text = "1. Introduction\n(1) ACCOUNT MANAGEMENT | DISABLE ACCOUNTS\nSome text."

    chunks = chunk_structured([_page(text)])

    assert all(chunk.metadata.control_enhancement is None for chunk in chunks)


def test_tiny_withdrawn_stub_is_merged_into_previous_unit_of_same_control() -> None:
    text = IA_2_PAGE + "\n(3) IDENTIFICATION AND AUTHENTICATION (ORGANIZATIONAL USERS) | LOCAL ACCESS\n[Withdrawn: Incorporated into IA-2(1).]"

    chunks = chunk_structured([_page(text)])

    # The stub is too small to be its own chunk (it would be heading-only)...
    assert len("[Withdrawn: Incorporated into IA-2(1).]") < MIN_UNIT_BODY_CHARS
    assert not any(chunk.metadata.control_enhancement == "IA-2(3)" for chunk in chunks)
    # ...but its text is kept verbatim inside the previous unit's chunk.
    assert "[Withdrawn: Incorporated into IA-2(1).]" in chunks[-1].text
    assert chunks[-1].metadata.control_enhancement == "IA-2(1)"


def test_csf_function_and_category_are_detected() -> None:
    text = (
        "GOVERN (GV): The organization's cybersecurity risk management strategy is established\n"
        "• Policy (GV.PO): Organizational cybersecurity policy is established, communicated, and\n"
        "enforced\n"
        "o GV.PO-01: Policy for managing cybersecurity risks is established"
    )

    chunks = chunk_structured([_page(text, source=CSF)])

    function_chunk, category_chunk = chunks  # exactly two units: Function line, Category
    assert function_chunk.metadata.csf_function == "GOVERN (GV)"
    assert category_chunk.metadata.csf_category == "GV.PO"
    # The Category inherits its Function; its prefix shows both levels.
    assert category_chunk.metadata.csf_function == "GOVERN (GV)"
    assert "GOVERN (GV) > Policy (GV.PO)" in category_chunk.text.split("\n")[0]
    # CSF heading lines hold content, so they stay in the body too.
    assert "GV.PO-01" in category_chunk.text


@pytest.mark.parametrize(
    "text, section, title",
    [
        ("2.1. Incident Response Life Cycle Model\nBody text.", "2.1", "Incident Response Life Cycle Model"),
        ("5.1 Identity\nBody text.", "5.1", "Identity"),
        ("3.1.1.2.\nPassword Verifiers\nBody text.", "3.1.1.2", "Password Verifiers"),
        ("Appendix A. CSF Core\nBody text.", "Appendix A", "CSF Core"),
        ("APPENDIX A\nGLOSSARY\nBody text.", "Appendix A", "GLOSSARY"),
        ("CHAPTER THREE\nTHE CONTROLS\nBody text.", "CHAPTER THREE", "THE CONTROLS"),
    ],
)
def test_section_heading_layouts_are_detected(text: str, section: str, title: str) -> None:
    # The corpus prints numbered/lettered headings in six different layouts.
    meta = chunk_structured([_page(text, source="any.pdf")])[0].metadata

    assert (meta.section, meta.section_title) == (section, title)


@pytest.mark.parametrize(
    "line",
    [
        "1 Some footnote text",                                       # no dot: a footnote
        "3.1.1",                                                      # bare table cell, no trailing dot
        "1. Compute the corresponding public key,",                    # list item ending with ","
        "3. Verifiers and CSPs SHOULD accept all printing ASCII [RFC20] characters and the",
        "3. Create the Organizational Profile. Determine what types",  # sentence break inside
    ],
)
def test_numbered_list_items_and_footnotes_are_not_headings(line: str) -> None:
    chunks = chunk_structured([_page(f"Intro text.\n{line}\nMore text.", source="any.pdf")])

    assert all(chunk.metadata.section is None for chunk in chunks)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Incident Response Life Cycle Model", True),
        ("IDENTIFICATION AND AUTHENTICATION", True),
        ("Recovery Requirements by IAL/AAL", True),
        ("Verifiers and CSPs SHALL require passwords that are used as a", False),
        ("Compute the corresponding public key,", False),
        ("lowercase start", False),
        ("Appendix A Glossary (supplier): Delete “[SP 800-161-1]”", False),
    ],
)
def test_looks_like_title(text: str, expected: bool) -> None:
    assert looks_like_title(text) is expected


# --- Oversized units and fallback splitting ------------------------------------

def test_oversized_unit_is_split_and_every_piece_keeps_its_heading_context() -> None:
    # ~3,000 characters of control body: far more than one 1,000-char chunk.
    body = " ".join(f"requirement{number:04d}" for number in range(250))
    text = f"AC-2\nACCOUNT MANAGEMENT\nControl:  {body}"

    chunks = chunk_structured([_page(text)], chunk_size=1000, chunk_overlap=200)

    assert len(chunks) > 1
    # The final chunk text INCLUDING the prefix never exceeds chunk_size.
    assert all(len(chunk.text) <= 1000 for chunk in chunks)
    # Every piece, not only the first, says which control it belongs to.
    assert all(chunk.text.startswith(f"{DOCUMENT_TITLES[SP_800_53]} | AC-2 ACCOUNT MANAGEMENT") for chunk in chunks)
    assert all(chunk.metadata.control_id == "AC-2" for chunk in chunks)


def test_unknown_document_without_structure_falls_back_to_plain_splitting() -> None:
    long_text = " ".join(f"word{number:04d}" for number in range(400))

    chunks = chunk_structured([_page(long_text, source="unknown-report.pdf")])

    assert len(chunks) > 1
    # No title is configured: the filename stem is the prefix, no structure fields.
    assert all(chunk.text.startswith("unknown-report\n") for chunk in chunks)
    assert all(chunk.metadata.section is None and chunk.metadata.control_id is None for chunk in chunks)


def test_empty_input_returns_no_chunks() -> None:
    assert chunk_structured([]) == []


def test_heading_with_no_body_produces_no_heading_only_chunk() -> None:
    # "3.1." directly followed by "3.1.1." has no text of its own.
    text = "3.1.\nRequirements by Authenticator Type\n3.1.1.\nPasswords\nPasswords are secrets."

    chunks = chunk_structured([_page(text, source="any.pdf")])

    assert len(chunks) == 1
    assert chunks[0].metadata.section == "3.1.1"


def test_find_units_returns_units_in_text_order() -> None:
    units = find_units("1. Introduction\nIntro body.\n2. Background\nBackground body.")

    assert [unit.label for unit in units] == ["1 Introduction", "2 Background"]
    # Units never overlap and move forward through the text.
    assert units[0].end <= units[1].start


# --- Page traceability ----------------------------------------------------------

def test_unit_crossing_a_page_break_records_its_real_page_range() -> None:
    page_158 = _page("AC-2\nACCOUNT MANAGEMENT\nControl:  Define and document account types;", page_number=158)
    page_159 = _page("b. Assign account managers; c. Require approvals for accounts.", page_number=159)

    chunks = chunk_structured([page_158, page_159])

    assert len(chunks) == 1
    # The chunk STARTS on page 158 and its text continues on page 159.
    assert (chunks[0].metadata.page_number, chunks[0].metadata.page_end) == (158, 159)
    assert "Assign account managers" in chunks[0].text


def test_single_page_chunk_has_equal_start_and_end_page() -> None:
    meta = chunk_structured([_page(IA_2_PAGE, page_number=159)])[0].metadata

    assert meta.page_number == meta.page_end == 159


def test_pages_are_processed_in_page_order_whatever_the_input_order() -> None:
    pages = [_page("2. Second\nLater text.", page_number=2, source="any.pdf"),
             _page("1. First\nEarlier text.", page_number=1, source="any.pdf")]

    chunks = chunk_structured(pages)

    assert [chunk.metadata.section for chunk in chunks] == ["1", "2"]


def test_documents_are_chunked_separately() -> None:
    chunks = chunk_structured([_page(IA_2_PAGE), _page("1. Overview\nCSF text.", source=CSF)])

    # A unit never mixes two documents: every chunk has exactly one source.
    assert {chunk.metadata.source for chunk in chunks} == {SP_800_53, CSF}
    assert chunks[-1].text.startswith(DOCUMENT_TITLES[CSF])


# --- Metadata, IDs and no mutation ----------------------------------------------

def test_structured_chunks_are_marked_and_get_s_ids() -> None:
    chunks = chunk_structured([_page(IA_2_PAGE, page_number=159)])

    assert all(chunk.metadata.chunking == "structured" for chunk in chunks)
    assert make_vector_id(chunks[0].metadata) == "nist-sp-800-53-r5-p159-s0"


def test_ids_are_unique_ascii_and_deterministic() -> None:
    pages = [_page(IA_2_PAGE, page_number=159), _page(IA_2_PAGE.replace("IA-2", "IA-3"), page_number=160)]

    first_run = [make_vector_id(chunk.metadata) for chunk in chunk_structured(pages)]
    second_run = [make_vector_id(chunk.metadata) for chunk in chunk_structured(pages)]

    assert first_run == second_run                      # same input -> same IDs
    assert len(set(first_run)) == len(first_run)        # no duplicates
    assert all(vector_id.isascii() for vector_id in first_run)


def test_chunk_index_counts_chunks_starting_on_each_page() -> None:
    chunks = chunk_structured([_page(IA_2_PAGE, page_number=159)])

    # Both units start on page 159, so they are s0 and s1.
    assert [chunk.metadata.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_input_pages_are_not_modified() -> None:
    page = _page(IA_2_PAGE)
    # model_copy(deep=True) takes an independent snapshot to compare against.
    before = page.model_copy(deep=True)

    chunk_structured([page])

    assert page == before
