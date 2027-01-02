"""What one chat pane needs to draw itself.

Ask, Not in the document, and Your turn each fill one spec. The live chat
fragment then draws from that spec alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from setup.session import YOUR_TURN_FLOOR
from tour.chat.highlight import Highlight

_EMPTY_YOURS = "Type your own question below"
ALL_ANSWERS = 0
YOUR_TURN_INPUT = "your_box"


@dataclass(frozen=True)
class ScriptedQuestion:
    """One prepared question: the text, the empty-pane line, and the field."""

    question: str
    empty_text: str
    tip: str | None
    input_key: str
    highlight: Highlight = Highlight.CITE


@dataclass(frozen=True)
class PaneSpec:
    """One pane spec is everything one chat pane needs to draw itself.

    The three chat steps (Ask, Not in the document, Your turn) can share the
    one live chat fragment because each step only fills this spec.
    """

    # Where
    step: int
    # What is asked
    question: str | None
    input_key: str
    show_suggestions: bool
    # Empty pane
    empty_text: str
    tip: str | None
    # Which answers show
    since: int
    highlight: Highlight

    @classmethod
    def for_question(cls, script: ScriptedQuestion, step: int) -> PaneSpec:
        """The pane for one prepared question."""
        return cls(
            step=step,
            question=script.question,
            input_key=script.input_key,
            show_suggestions=False,
            empty_text=script.empty_text,
            tip=script.tip,
            since=ALL_ANSWERS,
            highlight=script.highlight,
        )

    @classmethod
    def for_your_turn(cls, step: int) -> PaneSpec:
        """The pane for Your turn, starting after the tour answers."""
        return cls(
            step=step,
            question=None,
            input_key=YOUR_TURN_INPUT,
            show_suggestions=True,
            empty_text=_EMPTY_YOURS,
            tip=None,
            since=int(st.session_state.get(YOUR_TURN_FLOOR) or ALL_ANSWERS),
            highlight=Highlight.LATEST,
        )
