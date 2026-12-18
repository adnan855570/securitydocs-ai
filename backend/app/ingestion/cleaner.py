"""Conservative removal of PDF extraction noise from DocumentPages (Step 7).

Pipeline position:  load_pdf -> clean_documents -> chunk_documents.
Raw extraction stays untouched in pdf_loader.py, so raw and cleaned text can
be compared and tested separately.

Every rule below comes from scripts/analyze_corpus_noise.py output, not from
benchmark results. Rules only remove text that carries no meaning on its own:
  1. Running headers / page numbers, ONLY as the leading (or trailing) run of
     lines on a page. A matching line in the middle of a page is kept.
  2. The "available free of charge from: <DOI>" publication boilerplate.
  3. Lines made only of underscores (drawn horizontal rules).
  4. Lines that are nothing but a bare URL (reference-list links).
  5. Whole table-of-contents pages (dot-leader lines).
Kept on purpose: headings, figure captions, appendices/tables, URLs inside
sentences, short lines and anything not proven to be boilerplate.
"""

import re
from collections.abc import Sequence

from app.models.document import DocumentPage

# --- Per-document running headers (from the noise analysis) -------------------
# Each pattern must match a WHOLE stripped line (re.fullmatch).

# Printed page numbers: arabic "17" or roman "xiii" (front matter).
_PAGE_NUMBER = re.compile(r"\d{1,3}|[ivx]{1,6}")


def _exact(*lines: str) -> tuple[re.Pattern[str], ...]:
    """Patterns that match these exact header lines (re.escape: no regex meaning)."""
    return tuple(re.compile(re.escape(line)) for line in lines)


# source filename -> lines that may be stripped from the TOP of each page.
# A document not listed here only gets the generic rules.
HEADER_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "nist-sp-800-53-r5.pdf": (
        # \s+ = the wide gap between the left and right header texts.
        re.compile(r"NIST SP 800-53, REV\. 5\s+SECURITY AND PRIVACY CONTROLS FOR INFORMATION SYSTEMS AND ORGANIZATIONS"),
        # Section label repeated on every page ("CHAPTER THREE", "APPENDIX C").
        re.compile(r"CHAPTER (?:ONE|TWO|THREE)|APPENDIX [A-C]|REFERENCES"),
        re.compile(r"PAGE \d+"),
        _PAGE_NUMBER,
    ),
    "nist-csf-2.0.pdf": (
        *_exact("NIST CSWP 29", "The NIST Cybersecurity Framework (CSF) 2.0", "February 26, 2024"),
        _PAGE_NUMBER,
    ),
    "nist-sp-800-61-r3.pdf": (
        *_exact(
            "NIST SP 800-61r3",
            "Incident Response Recommendations and",
            "Considerations for Cyber Risk Management",
            "April 2025",
        ),
        _PAGE_NUMBER,
    ),
    # 800-63B prints its page number at the BOTTOM (see FOOTER_PATTERNS).
    "nist-sp-800-63b-4.pdf": _exact(
        "NIST SP 800-63B-4",
        "July 2025",
        "Digital Identity Guidelines",
        "Authentication and Authenticator Management",
    ),
    "cisa-zero-trust-maturity-model-v2.pdf": (
        *_exact("TLP:CLEAR", "Zero Trust Maturity Model", "April 2023"),
        _PAGE_NUMBER,
    ),
}

# source filename -> lines that may be stripped from the BOTTOM of each page.
# Only 800-63B: in 800-53 a bare number on the last line is real content
# (errata tables end with page references), so it is NOT listed.
FOOTER_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "nist-sp-800-63b-4.pdf": (_PAGE_NUMBER,),
}

# --- Generic rules (all documents) ------------------------------------------------

# re.MULTILINE makes ^/$ match at each line. \s* may cross ONE line break, so
# both "...from: https://doi..." and the cover-page two-line form match.
_DOI_BOILERPLATE = re.compile(
    r"^[ \t]*This publication is available free of charge from:\s*https://doi\.org/\S+[ \t]*$",
    re.MULTILINE,
)
# A drawn horizontal rule: 5+ underscores and nothing else.
_UNDERSCORE_RULE = re.compile(r"_{5,}")
# A bare URL line. Quotes are excluded: errata lines like
# "https://doi.org/...800-53B”" are part of a "Change X to Y" sentence.
_BARE_URL = re.compile(r"https?://[^\s“”\"]+")
# TOC dot leaders: 5+ dots, optionally spaced (". . . . ." in 800-63B).
_DOT_LEADER = re.compile(r"(?:\.\s?){5,}")
# Every TOC page in the corpus scores >= 0.28; every other page scores 0.
TOC_LINE_SHARE = 0.25
# 3+ consecutive newlines -> one blank line (keeps paragraph boundaries).
_EXCESS_BLANK_LINES = re.compile(r"\n{3,}")


def clean_documents(pages: Sequence[DocumentPage]) -> list[DocumentPage]:
    """Clean every page independently; pages that end up empty are dropped."""
    # The walrus (:=) cleans once and keeps the result for the filter.
    return [cleaned for page in pages if (cleaned := clean_page(page)) is not None]


def clean_page(page: DocumentPage) -> DocumentPage | None:
    """Return a NEW page with noise removed, or None if nothing meaningful is left.

    Metadata (source, page_number, document_type) is copied unchanged;
    the original page object is never modified.
    """
    # A TOC page only points to other pages; its real content lives elsewhere.
    if is_toc_page(page.text):
        return None

    text = clean_text(page.text, page.metadata.source)
    if not text:
        return None
    # model_copy(update=...) builds a new model with only "text" replaced.
    return page.model_copy(update={"text": text})


def clean_text(text: str, source: str) -> str:
    """Apply all line-level rules to one page's text."""
    # Remove the DOI boilerplate first so it can't interrupt the header run.
    text = _DOI_BOILERPLATE.sub("", text)
    # Drop rules and bare URLs anywhere on the page; keep every other line.
    lines = [line for line in text.split("\n") if not _is_noise_line(line.strip())]

    # .get(source, ()) -> an empty tuple for documents without a profile.
    lines = _strip_leading(lines, HEADER_PATTERNS.get(source, ()))
    # Reverse, strip the "leading" run, reverse back = strip from the bottom.
    lines = _strip_leading(lines[::-1], FOOTER_PATTERNS.get(source, ()))[::-1]

    # Removed lines leave gaps; collapse them but keep paragraph breaks.
    return _EXCESS_BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()


def is_toc_page(text: str) -> bool:
    """True if at least TOC_LINE_SHARE of the non-blank lines have dot leaders."""
    lines = [line for line in text.split("\n") if line.strip()]
    if not lines:
        return False
    # sum() of booleans counts the matching lines.
    leader_lines = sum(bool(_DOT_LEADER.search(line)) for line in lines)
    return leader_lines / len(lines) >= TOC_LINE_SHARE


def _is_noise_line(stripped: str) -> bool:
    """A line that is only a drawn rule or only a bare URL."""
    return bool(_UNDERSCORE_RULE.fullmatch(stripped) or _BARE_URL.fullmatch(stripped))


def _strip_leading(lines: list[str], patterns: Sequence[re.Pattern[str]]) -> list[str]:
    """Drop blank/header lines from the start, stopping at the first real line.

    Two safety nets: stripping stops at the first non-header line, and each
    pattern is used at most once. So on a chapter's first page the running
    label "CHAPTER THREE" goes, but the real "CHAPTER THREE" heading under it stays.
    """
    unused = list(patterns)  # a copy: removing from it never touches the caller's tuple
    for position, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue  # blank lines inside the header block
        # next(...): the first unused pattern matching the whole line, else None.
        match = next((pattern for pattern in unused if pattern.fullmatch(stripped)), None)
        if match is None:
            return lines[position:]
        unused.remove(match)
    return []  # every line was header/blank
