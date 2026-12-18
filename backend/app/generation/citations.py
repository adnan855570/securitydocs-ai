"""Validate the model's [n] markers and map them to trusted sources (Step 11).

The answer TEXT is the single source of truth for what was cited: we parse
its markers instead of asking the model for a separate list of IDs, so the
two can never disagree.

Invalid markers (a number that was never supplied, e.g. [7] when only
[1]..[5] exist) are removed from the answer and reported in
`invalid_citation_ids`. Simple, visible, and no extra (paid) retry call.
"""

# re: regular expressions, used to find citation markers in the answer.
import re

from app.generation.models import SourceReference

# Matches "[3]" and "[1, 3]". \d+ = one or more digits; (?:\s*,\s*\d+)* =
# optionally more ", number" parts. The capture group holds "1, 3".
# Non-numeric brackets such as "[SP 800-63]" never match.
CITATION_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def cited_ids(answer: str) -> list[int]:
    """Every cited number, in order of first appearance, without repeats."""
    ids: list[int] = []
    for match in CITATION_PATTERN.finditer(answer):
        # group(1) = "1, 3" -> split on commas -> [1, 3].
        for part in match.group(1).split(","):
            number = int(part)
            if number not in ids:
                ids.append(number)
    return ids


def resolve_citations(
    answer: str, sources: list[SourceReference]
) -> tuple[str, list[SourceReference], list[int]]:
    """Map markers to sources; strip invalid ones.

    Returns (cleaned answer, cited sources in first-citation order, invalid IDs).
    Sources that were supplied but never cited are NOT returned as citations.
    """
    # Source numbers are temporary prompt IDs; the real metadata is ours.
    source_map = {source.source_id: source for source in sources}
    ordered = cited_ids(answer)
    # List comprehensions keep the first-appearance order.
    valid = [number for number in ordered if number in source_map]
    invalid = [number for number in ordered if number not in source_map]

    cleaned = answer
    if invalid:
        # Rewrite each marker keeping only valid numbers, so a hallucinated
        # [7] can never become a trusted citation.
        cleaned = CITATION_PATTERN.sub(lambda match: _keep_valid(match, source_map), answer)
        # Removing a marker can leave "claim ." -> tidy the space before punctuation.
        cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)

    return cleaned, [source_map[number] for number in valid], invalid


def _keep_valid(match: re.Match[str], source_map: dict[int, SourceReference]) -> str:
    """Replacement text for one marker: only its valid numbers, or nothing."""
    numbers = [part.strip() for part in match.group(1).split(",") if int(part) in source_map]
    # An empty string deletes the whole marker when none of its numbers is valid.
    return f"[{', '.join(numbers)}]" if numbers else ""
