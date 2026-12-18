"""Structure-aware chunking (Step 8 experiment).

Pipeline position:  load_pdf -> clean_documents -> chunk_structured.
The baseline chunker (chunker.py) is untouched; both exist so they can be compared.

Why: the recursive chunker cuts text wherever 1,000 characters run out, so a
heading like "IA-2 IDENTIFICATION AND AUTHENTICATION" can end up alone in one
chunk while its requirements start in the next. This chunker instead:

  1. Joins a document's pages into one text, remembering where each page starts.
  2. Detects headings with general patterns found in the corpus
     (scripts/analyze_document_structure.py): numbered sections, appendices,
     chapters, SP 800-53 controls and control enhancements, CSF 2.0
     Functions and Categories.
  3. Treats "heading + everything until the next heading" as one structural
     unit (tiny withdrawn stubs are folded into the previous unit of their control).
  4. Prefixes every chunk with a compact context line
     ("<document title> | <unit label>") and splits long units with the same
     recursive splitter, so every piece keeps its structural identity.
  5. Records the real page range of each piece (page_number .. page_end).

Rules are about document STRUCTURE, never about specific benchmark questions:
there is no special case for any control, category or page.
"""

# bisect: binary search in a sorted list (find which page an offset falls on).
import bisect
import re
from collections.abc import Sequence
# dataclass: a lightweight class for internal records (headings, units);
# replace() copies a frozen dataclass with some fields changed.
from dataclasses import dataclass, replace
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

# Reuse the baseline size/overlap/separators so CHUNKING STRATEGY is the only
# variable that changes between cleaned-v1 and structured-v1.
from app.ingestion.chunker import CHUNK_OVERLAP, CHUNK_SIZE, SEPARATORS
from app.models.document import DocumentChunk, DocumentChunkMetadata, DocumentPage

# --- Document titles for the context prefix --------------------------------
# Cleaning removed running headers, and with them the document title that some
# queries matched (Step 7 regressions). A short title in the prefix brings that
# signal back. An unknown document falls back to its filename stem.
DOCUMENT_TITLES: dict[str, str] = {
    "nist-sp-800-53-r5.pdf": "NIST SP 800-53 Rev. 5 Security and Privacy Controls",
    "nist-csf-2.0.pdf": "NIST Cybersecurity Framework (CSF) 2.0",
    "nist-sp-800-61-r3.pdf": "NIST SP 800-61 Rev. 3 Incident Response",
    "nist-sp-800-63b-4.pdf": "NIST SP 800-63B-4 Authentication and Authenticator Management",
    "cisa-zero-trust-maturity-model-v2.pdf": "CISA Zero Trust Maturity Model v2",
}

# A unit label longer than this is cut, so the prefix never eats the chunk.
MAX_LABEL_CHARS = 150

# --- Heading patterns (all matched against one STRIPPED line) ----------------

# SP 800-53 control heading: "AC-2" alone (title on the next line) or
# "AC-10 CONCURRENT SESSION CONTROL". (?P<name>...) = a named group;
# [^a-z]+ = a title with no lowercase letters (titles are ALL CAPS).
_CONTROL_LINE = re.compile(r"(?P<id>(?P<family>[A-Z]{2})-\d{1,2})(?:\s+(?P<title>[^a-z]+))?")
# A real control heading is followed within a few lines by one of these.
# (Appendix tables also list "AC-2" on its own line, but never with "Control:".)
_CONTROL_BODY_STARTS = ("Control:", "[Withdrawn")
CONTROL_LOOKAHEAD_LINES = 4

# SP 800-53 control enhancement: "(1) ACCOUNT MANAGEMENT | DISABLE ACCOUNTS".
# All caps with a "|" between the parent title and the enhancement title.
_ENHANCEMENT_LINE = re.compile(r"\((?P<number>\d{1,2})\)\s+(?P<title>[^a-z]*\|[^a-z]*)")
# A wrapped heading continues on lines with no lowercase letters at all.
_ALL_CAPS_LINE = re.compile(r"[^a-z]*[A-Z][^a-z]*")
# Note: a control's closing "References:" line is NOT a heading. It stays at
# the end of the control's last unit, as in the PDF. As its own unit it made
# ~260 tiny chunks that were mostly "<control ID + title> + [SP 800-xx]".

# A unit whose body is shorter than this (e.g. "[Withdrawn: Incorporated into
# IA-2(1).]") is merged into the previous unit of the SAME control. Alone, such
# a stub would be a heading-only chunk: the exact failure Step 8 is fixing.
MIN_UNIT_BODY_CHARS = 150

# CSF Function line in the Core: "GOVERN (GV): The organization's ...".
_CSF_FUNCTION = re.compile(r"(?P<name>[A-Z]{4,}) \((?P<code>[A-Z]{2})\):\s")
# CSF Category bullet: "• Policy (GV.PO): Organizational cybersecurity policy ...".
# [^()]+? = the shortest run of characters without parentheses (the name).
_CSF_CATEGORY = re.compile(r"• (?P<name>[^()]+?) \((?P<code>[A-Z]{2}\.[A-Z]{2})\):")

# Numbered section, title on the same line: "2.1. Incident Response Life Cycle Model",
# "5.1 Identity", "3.7   IDENTIFICATION AND AUTHENTICATION".
_NUMBERED_SAME_LINE = re.compile(r"(?P<number>\d{1,2}(?:\.\d{1,2}){0,4})(?P<dot>\.?)\s+(?P<title>\S.*)")
# Numbered section, number alone with a trailing dot (SP 800-63B): "3.1.1.2." then title.
# The dot matters: 800-63B tables have bare "3.1.1" cells that are NOT headings.
_NUMBER_ALONE = re.compile(r"(?P<number>\d{1,2}(?:\.\d{1,2}){0,4})\.")
# "Appendix A. CSF Core", "Appendix A." (title on next line), "APPENDIX A".
# (?i:...) makes only "appendix" case-insensitive.
_APPENDIX = re.compile(r"(?i:appendix) (?P<letter>[A-Z])\.?(?:\s+(?P<title>\S.*))?")
# "CHAPTER THREE" (title on the next line).
_CHAPTER = re.compile(r"CHAPTER [A-Z]+")
# Unnumbered back-matter sections that stand alone on a line.
_STANDALONE_SECTION = re.compile(r"References|REFERENCES|Glossary|GLOSSARY")

# A heading title is short and Title-Cased; list items and sentences are not.
MAX_TITLE_WORDS = 12
MAX_TITLE_CHARS = 90
# Share of words with 4+ letters that must start with a capital letter.
MIN_CAPITALIZED_SHARE = 0.75
# Substrings that never occur inside a real heading title in this corpus.
_NOT_IN_TITLES = (". ", ": ", "“", "”", '"')

# Which context fields each heading kind RESETS before setting its own.
# E.g. a new numbered section ends any control or CSF category we were in.
_CONTROL_FIELDS = ("control_family", "control_id", "control_title", "control_enhancement")
_CSF_FIELDS = ("csf_function", "csf_category")
_RESETS: dict[str, tuple[str, ...]] = {
    "section": ("section", "section_title", *_CONTROL_FIELDS, *_CSF_FIELDS),
    "control": (*_CONTROL_FIELDS, *_CSF_FIELDS),
    "enhancement": ("control_enhancement",),
    "csf_function": (*_CONTROL_FIELDS, *_CSF_FIELDS),
    "csf_category": ("csf_category",),
}


# frozen=True: instances can't be changed after creation (no hidden mutation).
@dataclass(frozen=True)
class Heading:
    """A detected heading: how many lines it uses, what it sets, its prefix label."""

    line_count: int          # lines the heading occupies (ID line + wrapped title)
    kind: str                # a key of _RESETS
    label: str               # compact text for the chunk prefix
    fields: dict[str, str]   # metadata this heading sets, e.g. {"control_id": "IA-2"}
    # True when the heading lines are ONLY a heading (sections, controls,
    # enhancements). Their text then moves into the prefix label instead of
    # the body: a blank line under a heading would otherwise let the splitter
    # strand the heading in a chunk of its own (the Step 7 IA-2 failure).
    # CSF Function/Category lines also hold their definition text, so False.
    label_replaces_lines: bool = True


@dataclass(frozen=True)
class Unit:
    """One structural unit: a text span of the document plus its context."""

    start: int               # character offset where the unit starts
    end: int                 # character offset just past the unit's end
    label: str | None        # None = text before the first heading (front matter)
    context: dict[str, str]  # structural metadata valid inside this unit
    kind: str | None = None  # heading kind that opened it (None = front matter)


def chunk_structured(
    pages: Sequence[DocumentPage],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """Split pages into structure-aware chunks, one document at a time.

    pages: Cleaned (or raw) pages; may contain several documents, in any mix.
    chunk_size: Maximum characters per chunk, INCLUDING the context prefix.
    chunk_overlap: Overlap used only when one unit must be split into pieces.
    Returns chunks in document order with chunking="structured" metadata.
    The input pages are only read, never modified.
    """
    # dict keeps insertion order, so documents come out in the order they came in.
    pages_by_source: dict[str, list[DocumentPage]] = {}
    for page in pages:
        # setdefault returns the existing list, or stores and returns a new [].
        pages_by_source.setdefault(page.metadata.source, []).append(page)

    chunks: list[DocumentChunk] = []
    for source_pages in pages_by_source.values():
        chunks.extend(_chunk_document(source_pages, chunk_size, chunk_overlap))
    return chunks


def _chunk_document(pages: list[DocumentPage], chunk_size: int, chunk_overlap: int) -> list[DocumentChunk]:
    """Chunk ONE document: join pages, find units, split units into chunks."""
    # sorted(..., key=...) orders pages by page number without changing the input list.
    pages = sorted((page for page in pages if page.text.strip()), key=lambda page: page.metadata.page_number)
    if not pages:
        return []

    text, page_starts = join_pages(pages)
    page_numbers = [page.metadata.page_number for page in pages]
    source = pages[0].metadata.source
    title = DOCUMENT_TITLES.get(source, Path(source).stem)

    chunks: list[DocumentChunk] = []
    # page number -> how many chunks already START on that page (for chunk_index).
    per_page_counts: dict[int, int] = {}
    for unit in find_units(text):
        prefix = _prefix(title, unit.label)
        for start, piece in _split_unit(text, unit, prefix, chunk_size, chunk_overlap):
            # The piece covers characters start .. start+len-1 of the joined text.
            page_start = _page_at(start, page_starts, page_numbers)
            page_end = _page_at(start + len(piece) - 1, page_starts, page_numbers)
            chunk_index = per_page_counts.get(page_start, 0)
            per_page_counts[page_start] = chunk_index + 1
            chunks.append(
                DocumentChunk(
                    # The prefix line comes first; the piece is the verbatim document text.
                    text=f"{prefix}\n{piece}",
                    metadata=DocumentChunkMetadata(
                        source=source,
                        page_number=page_start,
                        document_type=pages[0].metadata.document_type,
                        chunk_index=chunk_index,
                        chunking="structured",
                        page_end=page_end,
                        # ** unpacks the detected structure (control_id=..., section=...).
                        **unit.context,
                    ),
                )
            )
    return chunks


def join_pages(pages: list[DocumentPage]) -> tuple[str, list[int]]:
    """Join page texts with "\\n"; return the text and each page's start offset.

    A single newline (not a blank line) because a page break usually falls in
    the middle of a paragraph or control, not between sections.
    """
    page_starts: list[int] = []
    offset = 0
    for page in pages:
        page_starts.append(offset)
        offset += len(page.text) + 1  # +1 for the "\n" added between pages
    return "\n".join(page.text for page in pages), page_starts


def _page_at(offset: int, page_starts: list[int], page_numbers: list[int]) -> int:
    """Page number of the character at `offset` in the joined text."""
    # bisect_right counts the page starts <= offset; minus 1 = that page's index.
    return page_numbers[bisect.bisect_right(page_starts, offset) - 1]


# --- Finding structural units ---------------------------------------------------

def find_units(text: str) -> list[Unit]:
    """Cut a document's text into units: one per detected heading.

    Each unit runs from its heading to the next heading. Text before the first
    heading becomes an unlabeled unit. Metadata context is carried forward and
    updated per heading kind (see _RESETS).
    """
    lines = text.split("\n")
    # Start offset of every line: line i starts at line_starts[i].
    line_starts: list[int] = []
    offset = 0
    for line in lines:
        line_starts.append(offset)
        offset += len(line) + 1

    units: list[Unit] = []
    context: dict[str, str] = {}
    # Tuple unpacking assigns several variables at once: the currently open unit.
    unit_start, unit_label, unit_context, unit_kind = 0, None, {}, None
    index = 0
    while index < len(lines):
        heading = detect_heading(lines, index, context)
        if heading is None:
            index += 1
            continue
        # Close the unit that was open before this heading.
        units.append(Unit(unit_start, line_starts[index], unit_label, unit_context, unit_kind))
        # New context = old context minus the levels this kind resets, plus its fields.
        # | merges two dicts; values on the right win. A NEW dict is built each time.
        kept = {key: value for key, value in context.items() if key not in _RESETS[heading.kind]}
        context = kept | heading.fields
        # Skip the heading's own lines so a wrapped title line isn't re-detected.
        index += heading.line_count
        # The body starts after the heading lines when the label replaces them.
        # The `if ... else len(text)` guards a heading on the very last line.
        body_line = index if heading.label_replaces_lines else index - heading.line_count
        body_start = line_starts[body_line] if body_line < len(lines) else len(text)
        unit_start, unit_label, unit_context, unit_kind = body_start, heading.label, context, heading.kind
    units.append(Unit(unit_start, len(text), unit_label, unit_context, unit_kind))
    # Drop units that hold no text: a heading on the very first line leaves an
    # empty front-matter unit, and a heading followed directly by a sub-heading
    # ("3.1." then "3.1.1.") has no body of its own. No heading-only chunks.
    non_empty = [unit for unit in units if text[unit.start:unit.end].strip()]
    return _merge_stub_units(text, non_empty)


def _merge_stub_units(text: str, units: list[Unit]) -> list[Unit]:
    """Fold tiny units (withdrawn stubs) into the previous unit of the same control.

    Units are contiguous apart from the heading lines between them, so the
    merged span previous.start .. stub.end contains the stub's heading text
    verbatim. The merged unit keeps the PREVIOUS unit's label and metadata.
    """
    merged: list[Unit] = []
    for unit in units:
        body_length = len(text[unit.start:unit.end].strip())
        control_id = unit.context.get("control_id")
        # merged[-1] = the last unit kept so far (if any).
        same_control = bool(merged) and control_id is not None and merged[-1].context.get("control_id") == control_id
        if body_length < MIN_UNIT_BODY_CHARS and same_control:
            # Frozen dataclass: replace() builds a NEW Unit (only `end` changed)
            # spanning both, instead of editing the old one.
            merged[-1] = replace(merged[-1], end=unit.end)
        else:
            merged.append(unit)
    return merged


def detect_heading(lines: list[str], index: int, context: dict[str, str]) -> Heading | None:
    """Return the heading starting at lines[index], or None.

    context: metadata of the unit we are in; enhancements are only headings
    INSIDE a control (they need its control_id).
    Detectors are tried from most to least specific; the first hit wins.
    """
    if not lines[index].strip():
        return None
    detectors = (
        _control_heading,
        _enhancement_heading,
        _csf_function_heading,
        _csf_category_heading,
        _appendix_or_chapter_heading,
        _numbered_heading,
    )
    for detector in detectors:
        # Walrus (:=) calls the detector once and keeps its result for the test.
        if (heading := detector(lines, index, context)) is not None:
            return heading
    return None


def _next_nonblank(lines: list[str], index: int, count: int) -> list[tuple[int, str]]:
    """Up to `count` (line index, stripped text) pairs of non-blank lines after `index`."""
    found: list[tuple[int, str]] = []
    for position in range(index + 1, len(lines)):
        if lines[position].strip():
            found.append((position, lines[position].strip()))
            if len(found) == count:
                break
    return found


def _control_heading(lines: list[str], index: int, context: dict[str, str]) -> Heading | None:
    """SP 800-53 control: ID line (+ ALL-CAPS title lines) followed by "Control:"."""
    match = _CONTROL_LINE.fullmatch(lines[index].strip())
    if match is None:
        return None
    title_parts = [match["title"].strip()] if match["title"] else []
    last = index  # last line that belongs to the heading
    # Walk forward: title lines are ALL CAPS; the body must start with a known marker.
    for position, text in _next_nonblank(lines, index, CONTROL_LOOKAHEAD_LINES):
        if text.startswith(_CONTROL_BODY_STARTS):  # startswith accepts a tuple
            title = " ".join(title_parts)
            control_id = match["id"]
            return Heading(
                line_count=last - index + 1,
                kind="control",
                label=f"{control_id} {title}".strip(),
                fields={"control_family": match["family"], "control_id": control_id, "control_title": title},
            )
        if not _ALL_CAPS_LINE.fullmatch(text):
            return None  # prose before any "Control:" -> not a control heading
        title_parts.append(text)
        last = position
    return None  # no "Control:" close enough (e.g. an appendix table row)


def _enhancement_heading(lines: list[str], index: int, context: dict[str, str]) -> Heading | None:
    """SP 800-53 enhancement "(n) PARENT TITLE | ENHANCEMENT TITLE", inside a control."""
    match = _ENHANCEMENT_LINE.fullmatch(lines[index].strip())
    if match is None or "control_id" not in context:
        return None
    parts = [match["title"]]
    last = index
    # The title may wrap onto following ALL-CAPS lines ("[Withdrawn..." is body).
    for position, text in _next_nonblank(lines, index, 2):
        if not _ALL_CAPS_LINE.fullmatch(text) or text.startswith("["):
            break
        parts.append(text)
        last = position
    # Full printed title, "PARENT TITLE | ENHANCEMENT TITLE", on one line.
    title = " ".join(" ".join(parts).split())
    # 800-53 writes enhancement IDs as "IA-2(1)": the "(1)" belongs to the
    # control we are currently inside.
    enhancement_id = f"{context['control_id']}({match['number']})"
    return Heading(
        line_count=last - index + 1,
        kind="enhancement",
        label=f"{enhancement_id} {title}",
        fields={"control_enhancement": enhancement_id},
    )


def _csf_function_heading(lines: list[str], index: int, context: dict[str, str]) -> Heading | None:
    """CSF Core Function line, e.g. "GOVERN (GV): The organization's ..."."""
    # .match() anchors at the start only: the description continues on the line.
    match = _CSF_FUNCTION.match(lines[index].strip())
    if match is None:
        return None
    function = f"{match['name']} ({match['code']})"
    # The same line carries the Function's definition, so it stays in the body.
    return Heading(
        line_count=1, kind="csf_function", label=function, fields={"csf_function": function},
        label_replaces_lines=False,
    )


def _csf_category_heading(lines: list[str], index: int, context: dict[str, str]) -> Heading | None:
    """CSF Core Category bullet, e.g. "• Policy (GV.PO): ..."."""
    match = _CSF_CATEGORY.match(lines[index].strip())
    if match is None:
        return None
    category = f"{match['name']} ({match['code']})"
    # Show the parent Function in the label when we know it.
    label = f"{context['csf_function']} > {category}" if "csf_function" in context else category
    # The bullet line also holds the Category's description, so it stays in the body.
    return Heading(
        line_count=1, kind="csf_category", label=label, fields={"csf_category": match["code"]},
        label_replaces_lines=False,
    )


def _appendix_or_chapter_heading(lines: list[str], index: int, context: dict[str, str]) -> Heading | None:
    """"Appendix A. Title", "APPENDIX A" + title line, "CHAPTER THREE" + title line, "References"."""
    stripped = lines[index].strip()
    if _STANDALONE_SECTION.fullmatch(stripped):
        return Heading(line_count=1, kind="section", label=stripped, fields={"section": stripped})

    appendix = _APPENDIX.fullmatch(stripped)
    if appendix is not None:
        name = f"Appendix {appendix['letter']}"
        if appendix["title"]:
            # A same-line title must still look like one ("Appendix B for details..." is prose).
            return _section(name, appendix["title"], 1) if looks_like_title(appendix["title"]) else None
        return _section_with_title_below(lines, index, name)

    if _CHAPTER.fullmatch(stripped):
        return _section_with_title_below(lines, index, stripped)
    return None


def _numbered_heading(lines: list[str], index: int, context: dict[str, str]) -> Heading | None:
    """Numbered section: "2.1. Title" / "5.1 Title" on one line, or "3.1.1.2." then title."""
    stripped = lines[index].strip()
    alone = _NUMBER_ALONE.fullmatch(stripped)
    if alone is not None:
        return _section_with_title_below(lines, index, alone["number"])

    match = _NUMBERED_SAME_LINE.fullmatch(stripped)
    if match is None:
        return None
    # "1 Some text" is usually a footnote; a one-level number needs its dot ("1. Introduction").
    if "." not in match["number"] and not match["dot"]:
        return None
    return _section(match["number"], match["title"], 1) if looks_like_title(match["title"]) else None


def _section_with_title_below(lines: list[str], index: int, name: str) -> Heading | None:
    """A section name alone on its line, with its title on the next non-blank line."""
    following = _next_nonblank(lines, index, 1)
    if not following:
        return None
    # Unpack the single (line index, text) pair.
    position, title = following[0]
    if not looks_like_title(title):
        return None
    return _section(name, title, position - index + 1)


def _section(name: str, title: str, line_count: int) -> Heading:
    """Build a section heading (numbered, appendix or chapter)."""
    title = " ".join(title.split())  # collapse runs of spaces ("3.7   ACCESS ...")
    return Heading(
        line_count=line_count,
        kind="section",
        label=f"{name} {title}",
        fields={"section": name, "section_title": title},
    )


def looks_like_title(text: str) -> bool:
    """True for short, Title-Cased text without closing punctuation.

    "Incident Response Life Cycle Model" -> True
    "Verifiers and CSPs SHALL require passwords that are used as a" -> False
    "Compute the corresponding public key," -> False
    """
    words = text.split()
    if not 1 <= len(words) <= MAX_TITLE_WORDS or len(text) > MAX_TITLE_CHARS:
        return False
    # Titles start with a capital and don't end like a sentence or list item.
    if not text[0].isupper() or text[-1] in ".,;:":
        return False
    # No sentence break, colon clause or quotation inside: these reject list
    # items ("Create the Profile. Determine ...") and 800-53 errata lines
    # ("Appendix A Glossary (supplier): Delete “...”").
    # any() is True as soon as one marker occurs in the text.
    if any(marker in text for marker in _NOT_IN_TITLES):
        return False
    # Judge Title Case only on words with lowercase letters. ALL-CAPS words
    # (acronyms like ASCII, normative SHALL/SHOULD) say nothing about it and made
    # "Verifiers and CSPs SHOULD accept all printing ASCII ..." look like a title.
    # lstrip removes leading brackets/quotes so "(Throttling)" is judged by its "T".
    long_words = [word.lstrip("([“\"'") for word in words if len(word) >= 4 and word != word.upper()]
    if not long_words:
        return True  # an ALL-CAPS title ("ACCESS CONTROL") or only short words ("Data")
    # sum() of booleans counts the capitalized words.
    capitalized = sum(word[:1].isupper() for word in long_words)
    return capitalized / len(long_words) >= MIN_CAPITALIZED_SHARE


# --- Turning a unit into chunk pieces ------------------------------------------

def _prefix(title: str, label: str | None) -> str:
    """The context line put at the top of every chunk of a unit."""
    if label is None:
        return title  # front matter: only the document title is known
    # Long labels are cut so the prefix stays compact.
    if len(label) > MAX_LABEL_CHARS:
        label = label[: MAX_LABEL_CHARS - 3] + "..."
    return f"{title} | {label}"


def _split_unit(text: str, unit: Unit, prefix: str, chunk_size: int, chunk_overlap: int) -> list[tuple[int, str]]:
    """Split one unit into (start offset, piece text) pairs.

    The budget per piece is chunk_size minus the prefix line, so the FINAL
    chunk (prefix + "\\n" + piece) never exceeds chunk_size.
    """
    raw = text[unit.start:unit.end]
    body = raw.strip()
    # Leading whitespace removed by strip() shifts the real start offset.
    body_start = unit.start + (len(raw) - len(raw.lstrip()))

    budget = chunk_size - len(prefix) - 1  # -1 for the "\n" after the prefix
    if len(body) <= budget:
        return [(body_start, body)]  # the whole unit fits in one chunk

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=budget,
        # Overlap must stay below the piece size; cap it at half the budget.
        chunk_overlap=min(chunk_overlap, budget // 2),
        separators=SEPARATORS,
        # add_start_index=True stores each piece's offset inside `body` in its metadata.
        add_start_index=True,
    )
    pieces: list[tuple[int, str]] = []
    for document in splitter.create_documents([body]):
        start_index = document.metadata["start_index"]
        # LangChain uses -1 if it couldn't locate the piece; page citations would be wrong.
        if start_index < 0:
            raise ValueError(f"Could not locate a chunk piece inside unit '{unit.label}'")
        pieces.append((body_start + start_index, document.page_content))
    return pieces
