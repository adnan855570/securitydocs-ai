"""Tests for app.retrieval.tokenizer (Step 9): identifiers must stay searchable."""

import pytest

from app.retrieval.tokenizer import STOP_WORDS, tokenize


def test_normal_words_are_lowercased_and_split_on_spaces() -> None:
    assert tokenize("Account Management Policy") == ["account", "management", "policy"]


def test_case_does_not_change_tokens() -> None:
    # Query "ia-2" must match corpus text "IA-2".
    assert tokenize("IA-2 Identification") == tokenize("ia-2 IDENTIFICATION")


# parametrize: one test run per (text, expected tokens) pair.
@pytest.mark.parametrize(
    "text, expected",
    [
        ("IA-2", ["ia-2"]),                    # control ID stays one token
        ("IA-2(1)", ["ia-2(1)"]),              # enhancement number stays attached
        ("AC-2", ["ac-2"]),
        ("IR-4", ["ir-4"]),
        ("GV.SC-01", ["gv.sc-01"]),            # CSF subcategory: dot and hyphen kept
        ("SP 800-63B", ["sp", "800-63b"]),     # publication number kept whole
        ("800-53", ["800-53"]),
    ],
)
def test_cybersecurity_identifiers_stay_whole(text: str, expected: list[str]) -> None:
    assert tokenize(text) == expected


def test_letter_only_compound_keeps_whole_form_and_its_words() -> None:
    # "GV.SC" has no digit: the compound AND its parts are searchable.
    assert tokenize("GV.SC") == ["gv.sc", "gv", "sc"]
    assert tokenize("phishing-resistant") == ["phishing-resistant", "phishing", "resistant"]


def test_enhancement_and_parent_control_are_different_tokens() -> None:
    # Keeps "IA-2" queries from matching every IA-2(n) enhancement equally.
    assert "ia-2" not in tokenize("IA-2(1)")


@pytest.mark.parametrize("text", ["AC-2.", "AC-2,", "(AC-2)", "AC-2:", "“AC-2”"])
def test_surrounding_punctuation_is_not_part_of_the_identifier(text: str) -> None:
    assert tokenize(text) == ["ac-2"]


def test_identifier_inside_a_question() -> None:
    assert tokenize("What does control enhancement IA-2(1) require?") == [
        "what", "does", "control", "enhancement", "ia-2(1)", "require",
    ]


def test_stop_words_are_removed() -> None:
    assert tokenize("the purpose of the GOVERN function") == ["purpose", "govern", "function"]
    # Sanity: the list is the small standard one, not a custom benchmark list.
    assert len(STOP_WORDS) == 33


def test_no_stemming_plural_stays_different() -> None:
    assert tokenize("passwords") == ["passwords"]
    assert tokenize("password") == ["password"]


def test_repeated_words_are_kept_for_term_frequency() -> None:
    assert tokenize("access control access") == ["access", "control", "access"]


@pytest.mark.parametrize("text", ["", "   ", "?!...", "• – “ ”", "(  )"])
def test_empty_or_punctuation_only_text_gives_no_tokens(text: str) -> None:
    assert tokenize(text) == []


def test_tokenizer_is_deterministic() -> None:
    text = "IA-2(1) MULTI-FACTOR AUTHENTICATION TO PRIVILEGED ACCOUNTS"
    assert tokenize(text) == tokenize(text)
