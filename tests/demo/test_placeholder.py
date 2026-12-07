"""The no-model sample answers open with the fact and do not repeat the quote."""

from answer.generate.placeholder import (
    LAW_PLACEHOLDER,
    TERM_PLACEHOLDER,
    shape_placeholder_answer,
)


def test_term_placeholder_keeps_the_fact_and_drops_the_quote() -> None:
    canned = (
        "3 years\n\n"
        "This Agreement shall remain in effect for a period of three (3) years "
        "from the date of signing."
    )
    shaped = shape_placeholder_answer(canned)
    assert shaped == TERM_PLACEHOLDER
    assert shaped.startswith("Three years.")
    assert "survive termination" in shaped
    assert "This Agreement shall remain" not in shaped
    assert "Section" not in shaped


def test_law_placeholder_opens_with_spain() -> None:
    canned = (
        "Spain / Madrid\n\n"
        "This Agreement shall be governed by the laws of Spain. "
        "Any dispute arising hereunder shall be resolved exclusively in the courts of Madrid."
    )
    shaped = shape_placeholder_answer(canned)
    assert shaped == LAW_PLACEHOLDER
    assert shaped.startswith("Spain.")
    assert "Madrid" in shaped
    assert "shall be governed" not in shaped


def test_other_answers_are_left_alone() -> None:
    refusal = "This isn't in the document, so I won't guess. Ask about something it covers."
    assert shape_placeholder_answer(refusal) == refusal
    written = "Three years. Already written."
    assert shape_placeholder_answer(written) == written
