"""The chat shared by Ask, Not in the document, and Your turn.

Send queues the question and reruns this fragment. The next pass paints the
waiting bubble, then looks the question up. The look-up stays last so a step
change still reruns the whole page.
"""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from question.queue import queue_question
from setup.session_keys import YOUR_TURN_FLOOR
from setup.settings import DemoSettings
from steps.chat.lookup import run_lookup
from steps.chat.pane import paint_pane
from steps.chat.turns import pairs, pending, settle_status, sync_page

_EMPTY_YOURS = "Type your own question below"


@dataclass(frozen=True)
class ScriptedQuestion:
    """One prepared question: the text, the empty-pane line, and the field."""

    question: str
    intro: str
    tip: str | None
    field_key: str
    highlight: str = "cite"


@dataclass(frozen=True)
class PaneSpec:
    """One chat pane: the step, the field, and how the transcript is sliced."""

    step: int
    field_key: str
    scripted: str | None
    intro: str
    tip: str | None
    suggestions: bool
    floor: int
    highlight: str


def render_scripted_chat(
    script: ScriptedQuestion,
    *,
    step: int,
    settings: DemoSettings,
    show_sidebar: bool,
) -> None:
    """One prefilled question. Send is the only way to ask it.

    Story: the visitor sends the one question this step prepared.
    Steps: settle the status line, build the pane, then paint it.
    Downstream: Next stays outside the pane fragment.
    """
    # Step 1: drop a leftover answering line.
    settle_status()
    # Step 2: the prepared question, with no suggestion list.
    spec = _scripted_pane(script, step)
    # Step 3: the two panes.
    _paint_row(spec, settings=settings, show_sidebar=show_sidebar)


def render_open_chat(
    *,
    settings: DemoSettings,
    show_sidebar: bool,
    step: int,
) -> None:
    """Your turn. Suggestions are a list, not buttons.

    Story: the visitor asks their own question about the sample.
    Steps: settle the status line, build the pane from the floor, then paint it.
    Downstream: Finish tour opens the close.
    """
    # Step 1: drop a leftover answering line.
    settle_status()
    # Step 2: only the questions asked after Your turn opened.
    spec = _open_pane(step)
    # Step 3: the two panes.
    _paint_row(spec, settings=settings, show_sidebar=show_sidebar)


def _scripted_pane(script: ScriptedQuestion, step: int) -> PaneSpec:
    """The pane for one prepared question."""
    return PaneSpec(
        step=step,
        field_key=script.field_key,
        scripted=script.question,
        intro=script.intro,
        tip=script.tip,
        suggestions=False,
        floor=0,
        highlight=script.highlight,
    )


def _open_pane(step: int) -> PaneSpec:
    """The pane for Your turn, starting after the tour answers."""
    return PaneSpec(
        step=step,
        field_key="your_box",
        scripted=None,
        intro=_EMPTY_YOURS,
        tip=None,
        suggestions=True,
        floor=int(st.session_state.get(YOUR_TURN_FLOOR) or 0),
        highlight="latest",
    )


def _paint_row(spec: PaneSpec, *, settings: DemoSettings, show_sidebar: bool) -> None:
    """The pane row. The fragment inside it owns Send and the look-up."""
    with st.container(key="pane_row"):
        _tour_panes(spec, settings=settings, show_sidebar=show_sidebar)


@st.fragment(key="tour_panes")
def _tour_panes(spec: PaneSpec, *, settings: DemoSettings, show_sidebar: bool) -> None:
    """The two panes. A click here reruns this fragment, not the whole page.

    Story: Send queues the question and reruns this fragment. The next pass
    paints the waiting bubble, then looks the question up.
    Steps: mark the page, paint the chat, queue a send, then look the question up.
    Downstream: Next stays outside, so a step change still reruns the script.
    """
    # Step 1: the cited page, before the viewer paints.
    sync_page(spec.highlight, spec.scripted or "", spec.floor)
    waiting = pending(spec.scripted, floor=spec.floor)
    # Step 2: one scripted reply, or the open transcript after the floor.
    turns = _pane_turns(spec)
    sent = paint_pane(
        step=spec.step,
        turns=turns,
        pending=waiting,
        tip=spec.tip if turns and not waiting else None,
        suggestions=spec.suggestions,
        field_key=spec.field_key,
        scripted=spec.scripted,
        empty=spec.intro,
    )
    # Step 3: Send queues the question and stays in this fragment.
    if sent:
        queue_question(st.session_state, sent)
        _rerun_fragment_or_app()
    # Step 4: the look-up, without painting any other step.
    run_lookup(
        settings=settings,
        show_sidebar=show_sidebar,
        only=spec.scripted,
        floor=spec.floor,
    )


def _pane_turns(spec: PaneSpec) -> list[tuple[str, dict]]:
    """The replies this pane shows. A scripted step keeps only its own question."""
    if spec.scripted:
        return [pair for pair in pairs(0) if pair[0] == spec.scripted][-1:]
    return pairs(spec.floor)


def _rerun_fragment_or_app() -> None:
    """Stay inside the pane fragment. A full script run still reruns the page."""
    ctx = get_script_run_ctx()
    if ctx is not None and ctx.fragment_ids_this_run:
        st.rerun(scope="fragment")
    st.rerun()
