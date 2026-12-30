"""The chat shared by Ask, Not in the document, and Your turn."""

from __future__ import annotations

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from question.queue import queue_question
from setup.session_keys import YOUR_TURN_FLOOR
from setup.settings import DemoSettings
from steps.chat.lookup import run_lookup
from steps.chat.pane import paint_pane
from steps.chat.turns import pairs, pending, settle_status, sync_page

_EMPTY_YOURS = "Type your own question below"


def render_scripted_chat(
    *,
    settings: DemoSettings,
    show_sidebar: bool,
    step: int,
    question: str,
    intro: str,
    tip: str | None,
    field_key: str,
    highlight: str = "cite",
) -> None:
    """One prefilled question. Send is the only way to ask it.

    Story: the visitor sends the one question this step prepared.
    Steps: settle the status line, then paint the two panes.
    Downstream: Next stays outside the pane fragment.
    """
    settle_status()
    with st.container(key="pane_row"):
        _tour_panes(
            settings=settings,
            show_sidebar=show_sidebar,
            step=step,
            field_key=field_key,
            scripted=question,
            intro=intro,
            tip=tip,
            suggestions=False,
            floor=0,
            highlight=highlight,
        )


def render_open_chat(
    *,
    settings: DemoSettings,
    show_sidebar: bool,
    step: int,
) -> None:
    """Your turn. Suggestions are a list, not buttons.

    Story: the visitor asks their own question about the sample.
    Steps: settle the status line, then paint the two panes from the floor.
    Downstream: Finish tour opens the close.
    """
    settle_status()
    floor = int(st.session_state.get(YOUR_TURN_FLOOR) or 0)
    with st.container(key="pane_row"):
        _tour_panes(
            settings=settings,
            show_sidebar=show_sidebar,
            step=step,
            field_key="your_box",
            scripted=None,
            intro=_EMPTY_YOURS,
            tip=None,
            suggestions=True,
            floor=floor,
            highlight="latest",
        )


@st.fragment(key="tour_panes")
def _tour_panes(
    *,
    settings: DemoSettings,
    show_sidebar: bool,
    step: int,
    field_key: str,
    scripted: str | None,
    intro: str,
    tip: str | None,
    suggestions: bool,
    floor: int,
    highlight: str,
) -> None:
    """The two panes. A click here reruns this fragment, not the whole page.

    Story: the document stays on the left, and the chat stays on the right.
    Steps: mark the page, paint the chat, queue a send, then look the question up.
    Downstream: Next stays outside, so a step change still reruns the script.
    """
    # Step 1: the cited page, before the viewer paints.
    sync_page(highlight, scripted or "", floor)
    waiting = pending(scripted, floor=floor)
    # Step 2: one scripted reply, or the open transcript after the floor.
    if scripted:
        turns = [pair for pair in pairs(0) if pair[0] == scripted][-1:]
    else:
        turns = pairs(floor)
    sent = paint_pane(
        step=step,
        turns=turns,
        pending=waiting,
        tip=tip if turns and not waiting else None,
        suggestions=suggestions,
        field_key=field_key,
        scripted=scripted,
        empty=intro,
    )
    # Step 3: Send queues the question and stays in this fragment.
    if sent:
        queue_question(st.session_state, sent)
        _rerun_fragment_or_app()
    # Step 4: the look-up, without painting any other step.
    run_lookup(settings=settings, show_sidebar=show_sidebar, only=scripted, floor=floor)


def _rerun_fragment_or_app() -> None:
    """Stay inside the pane fragment. A full script run still reruns the page."""
    ctx = get_script_run_ctx()
    if ctx is not None and ctx.fragment_ids_this_run:
        st.rerun(scope="fragment")
    st.rerun()
