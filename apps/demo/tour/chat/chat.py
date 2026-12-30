"""The chat shared by Ask, Not in the document, and Your turn.

Send queues the question and reruns this fragment. The next pass paints the
waiting bubble, then looks the question up. The look-up stays last so a step
change still reruns the whole page.
"""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from ask.answer_once import queue_question
from setup.session import YOUR_TURN_FLOOR
from setup.settings import DemoSettings
from tour.chat.answer_queued import run_lookup
from tour.chat.highlight import Highlight
from tour.chat.pane import paint_pane
from tour.chat.transcript import pairs, pending, settle_status, sync_page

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
    one ``tour_panes`` fragment because each step only fills this spec.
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


def render_scripted_chat(
    script: ScriptedQuestion,
    *,
    step: int,
    settings: DemoSettings,
) -> None:
    """One prefilled question. Send is the only way to ask it.

    Story: the visitor sends the one question this step prepared.
    Steps: settle the status line, build the pane, then paint it.
    Downstream: Next stays outside the pane fragment.
    """
    # Step 1: drop a leftover answering line.
    settle_status()
    # Step 2: the prepared question, with no suggestion list.
    spec = PaneSpec.for_question(script, step)
    # Step 3: the two panes.
    _paint_row(spec, settings=settings)


def render_open_chat(
    *,
    settings: DemoSettings,
    step: int,
) -> None:
    """Your turn. Suggestions are a list, not buttons.

    Story: the visitor asks their own question about the sample.
    Steps: settle the status line, build the pane from the first open row, then paint it.
    Downstream: Finish tour opens the close.
    """
    # Step 1: drop a leftover answering line.
    settle_status()
    # Step 2: only the questions asked after Your turn opened.
    spec = PaneSpec.for_your_turn(step)
    # Step 3: the two panes.
    _paint_row(spec, settings=settings)


def _paint_row(spec: PaneSpec, *, settings: DemoSettings) -> None:
    """The pane row. The fragment inside it owns Send and the look-up."""
    with st.container(key="pane_row"):
        _tour_panes(spec, settings=settings)


@st.fragment(key="tour_panes")
def _tour_panes(spec: PaneSpec, *, settings: DemoSettings) -> None:
    """The two panes. A click here reruns this fragment, not the whole page.

    Story: Send queues the question and reruns this fragment. The next pass
    paints the waiting bubble, then looks the question up.
    Steps: mark the page, paint the chat, queue a send, then look the question up.
    Downstream: Next stays outside, so a step change still reruns the script.
    """
    # Step 1: the cited page, before the viewer paints.
    sync_page(spec.highlight, spec.question or "", spec.since)
    waiting = pending(spec.question, since=spec.since)
    # Step 2: one prepared reply, or the open transcript from this row on.
    turns = _pane_turns(spec)
    sent = paint_pane(
        step=spec.step,
        turns=turns,
        pending=waiting,
        tip=spec.tip if turns and not waiting else None,
        suggestions=spec.show_suggestions,
        field_key=spec.input_key,
        scripted=spec.question,
        empty=spec.empty_text,
    )
    # Step 3: Send queues the question and stays in this fragment.
    if sent:
        queue_question(st.session_state, sent)
        _rerun_fragment_or_app()
    # Step 4: the look-up, without painting any other step.
    run_lookup(
        settings=settings,
        only_question=spec.question,
        since=spec.since,
    )


def _pane_turns(spec: PaneSpec) -> list[tuple[str, dict]]:
    """The replies this pane shows. A prepared step keeps only its own question."""
    if spec.question:
        return [pair for pair in pairs(ALL_ANSWERS) if pair[0] == spec.question][-1:]
    return pairs(spec.since)


def _rerun_fragment_or_app() -> None:
    """Stay inside the pane fragment. A full script run still reruns the page."""
    ctx = get_script_run_ctx()
    if ctx is not None and ctx.fragment_ids_this_run:
        st.rerun(scope="fragment")
    st.rerun()
