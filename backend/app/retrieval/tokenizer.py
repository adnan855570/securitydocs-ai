"""Lexical tokenizer for cybersecurity text (Step 9, used by BM25).

BM25 only matches EXACT tokens, so how text is cut into tokens decides what
can be found. A naive "split on punctuation" tokenizer would turn "IA-2(1)"
into "ia", "2", "1": three common pieces that match hundreds of chunks.
This tokenizer keeps identifiers whole instead:

    "IA-2(1)"      -> ["ia-2(1)"]
    "GV.SC-01"     -> ["gv.sc-01"]
    "SP 800-63B"   -> ["sp", "800-63b"]
    "GV.SC"        -> ["gv.sc", "gv", "sc"]
    "multi-factor" -> ["multi-factor", "multi", "factor"]

Rules (general, never about specific benchmark questions):
  1. Lowercase everything (case never changes meaning for search here).
  2. A token is letters/digits, optionally joined by INTERNAL "." or "-"
     ("ac-2", "800-53", "gv.sc"), optionally followed by an attached number
     in parentheses ("ia-2(1)"). Trailing punctuation is never part of a token.
  3. A compound WITH a digit is an identifier and stays atomic: its pieces
     ("ia", "2") would only add noise. A compound of letters only
     ("phishing-resistant") also emits its words, so "phishing" still matches.
  4. Very common English words (Lucene's standard stop list) are dropped.
  5. No stemming: "password" and "passwords" stay different tokens.
     Stemming would also mangle identifiers; dense retrieval covers paraphrases.
"""

import re

# One token: alphanumeric runs joined by "." or "-" + an optional "(digits)".
#   [a-z0-9]+              first run, e.g. "ia" or "800"
#   (?:[.-][a-z0-9]+)*     more runs, each after ONE "." or "-": "-2", ".sc", "-01"
#   (?:\(\d{1,3}\))?       an attached enhancement number such as "(1)"
# (?:...) groups without capturing. Because every "." / "-" must be followed by
# a letter or digit, a sentence-final "AC-2." yields "ac-2", not "ac-2.".
_TOKEN = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*(?:\(\d{1,3}\))?")

# Splits a letter-only compound ("multi-factor", "gv.sc") into its words.
_COMPOUND_SEPARATOR = re.compile(r"[.-]")

# Parts shorter than this ("e" from "e.g") carry no meaning on their own.
MIN_PART_CHARS = 2

# Lucene's default English stop words (the classic StandardAnalyzer list).
# A frozenset is an unchangeable set: fast "in" checks, safe as a constant.
STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in",
    "into", "is", "it", "no", "not", "of", "on", "or", "such", "that", "the",
    "their", "then", "there", "these", "they", "this", "to", "was", "will", "with",
})


def tokenize(text: str) -> list[str]:
    """Turn text into lowercase search tokens, keeping cybersecurity identifiers whole.

    Returns tokens in reading order, duplicates included: BM25 needs to know
    how often each term occurs (term frequency). An empty or punctuation-only
    text returns [].
    """
    tokens: list[str] = []
    # finditer yields every non-overlapping match, left to right;
    # match.group() is the matched text.
    for match in _TOKEN.finditer(text.lower()):
        token = match.group()
        if token in STOP_WORDS:
            continue
        tokens.append(token)
        tokens.extend(_compound_parts(token))
    return tokens


def _compound_parts(token: str) -> list[str]:
    """Words inside a letter-only compound ("phishing-resistant" -> both words).

    Identifiers (any digit) and simple words return [] so they stay atomic.
    """
    # any(...) is True if at least one character is a digit.
    is_identifier = any(character.isdigit() for character in token)
    # A simple word has no separator, so there is nothing to split.
    if is_identifier or not _COMPOUND_SEPARATOR.search(token):
        return []
    # Keep parts that are long enough and not stop words ("state-of-the-art" -> "state", "art").
    return [
        part
        for part in _COMPOUND_SEPARATOR.split(token)
        if len(part) >= MIN_PART_CHARS and part not in STOP_WORDS
    ]
