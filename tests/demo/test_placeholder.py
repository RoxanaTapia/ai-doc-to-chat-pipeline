"""The no-model sample answers open with the fact and do not repeat the quote."""

from ai_doc.rag.answer.checks import INSUFFICIENT_CONTEXT_ANSWER
from ask.generate.placeholder import (
    LAW_PLACEHOLDER,
    TERM_PLACEHOLDER,
    shape_placeholder_answer,
)
from tour.copy.pick_sentence import visitor_not_found
from tour.copy.sentences import VISITOR_NOT_FOUND


def test_term_placeholder_keeps_the_fact_and_drops_the_quote() -> None:
    """Term placeholder keeps the fact and drops the quote."""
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
    """Law placeholder opens with spain."""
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


def test_engine_refusal_renders_the_visitor_line() -> None:
    """The demo shows its own not-found sentence. A normal answer is unchanged."""
    shown = visitor_not_found(INSUFFICIENT_CONTEXT_ANSWER, "What's the penalty fee?")
    assert shown == VISITOR_NOT_FOUND
    assert shown == (
        "This document doesn't cover that. I only answer from what's on its pages, "
        "so you'll never get a guess."
    )
    assert INSUFFICIENT_CONTEXT_ANSWER not in (shown or "")
    flagged = visitor_not_found("anything", refusal=True)
    assert flagged == VISITOR_NOT_FOUND
    normal = "Three years. The agreement remains in effect for three years from signing."
    assert visitor_not_found(normal, "How long does this last?") is None


def test_other_answers_are_left_alone() -> None:
    """Other answers are left alone."""
    refusal = "This isn't in the document, so I won't guess. Ask about something it covers."
    assert shape_placeholder_answer(refusal) == refusal
    written = "Three years. Already written."
    assert shape_placeholder_answer(written) == written
