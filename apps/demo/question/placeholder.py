"""Question, generate: shape the no-model sample answers the same way a hosted model writes."""

from __future__ import annotations

TERM_PLACEHOLDER = (
    "Three years. The agreement remains in effect for three years from the date of signing, "
    "and the obligations of confidentiality survive termination."
)
LAW_PLACEHOLDER = (
    "Spain. The agreement is governed by the laws of Spain, "
    "and disputes are resolved in the courts of Madrid."
)

# The frozen retrieval stub still returns a short fact plus a verbatim quote.
_STUB_TERM = "3 years\n\nThis Agreement shall remain in effect"
_STUB_LAW = "Spain / Madrid\n\nThis Agreement shall be governed"


def shape_placeholder_answer(answer: str) -> str:
    """Rewrite a canned sample answer into a direct fact plus a plain explanation.

    Story: with no hosted model, the sample still has to look like a real answer.
    The source card already shows the quote, so the answer does not repeat it.
    Steps: match the two canned openings, and leave every other answer as it is.
    """
    text = answer or ""
    if text.startswith(_STUB_TERM):
        return TERM_PLACEHOLDER
    if text.startswith(_STUB_LAW):
        return LAW_PLACEHOLDER
    return text
