"""The chat shared by Ask, Not in the document, and Your turn.

Send queues the question and reruns this fragment. The next pass paints the
waiting bubble, then looks the question up. The look-up stays last so a step
change still reruns the whole page.
"""

from __future__ import annotations

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from question.answer_once import queue_question
from setup.settings import DemoSettings
from tour.chat.answer_queued import run_lookup
from tour.chat.pane import paint_pane
from tour.chat.pane_spec import ALL_ANSWERS, PaneSpec, ScriptedQuestion
from tour.chat.transcript import pairs, pending, settle_status, sync_page

CHAT_ROW_KEY = "pane_row"
LIVE_CHAT_FRAGMENT = "tour_panes"
NO_PREPARED_QUESTION = ""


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
    _draw_chat_row(spec, settings=settings)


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
    _draw_chat_row(spec, settings=settings)


def _draw_chat_row(spec: PaneSpec, *, settings: DemoSettings) -> None:
    """Put the live chat pane in the page row.

    Story: the document and the chat sit in one row. Send should refresh only
    the chat, so the live pane is a fragment inside this row. Next stays
    outside, so a step change still reruns the whole page.
    Steps: open the row, then draw the live chat pane.
    Downstream: the fragment owns Send and the look-up.
    """
    # Step 1: the row that holds the document and the chat.
    with st.container(key=CHAT_ROW_KEY):
        # Step 2: the live chat pane.
        _live_chat_pane(spec, settings=settings)


@st.fragment(key=LIVE_CHAT_FRAGMENT)
def _live_chat_pane(spec: PaneSpec, *, settings: DemoSettings) -> None:
    """The live chat pane. Send reruns this fragment, not the whole page.

    Story: a Streamlit fragment can rerun on its own. This one exists so Send
    can queue a question and refresh only the chat pane. A step change still
    reruns the whole page, because Next sits outside the fragment.
    Steps: sync the page, draw the pane, queue the question and rerun the
    fragment, then run the lookup.
    Downstream: the lookup writes the answer. The next fragment pass paints it.
    """
    # Step 1: sync the page.
    _sync_cited_page(spec)
    # Step 2: draw the pane.
    sent = _draw_pane(spec)
    # Step 3: queue the question and rerun the fragment.
    _queue_send_and_rerun(sent)
    # Step 4: run the lookup.
    run_lookup(spec, settings=settings)


def _sync_cited_page(spec: PaneSpec) -> None:
    """Mark the cited page before the viewer paints."""
    sync_page(spec.highlight, spec.question or NO_PREPARED_QUESTION, spec.since)


def _draw_pane(spec: PaneSpec) -> str | None:
    """Draw the two panes. Send returns the question, or None."""
    waiting = pending(spec.question, since=spec.since)
    turns = _answers_this_pane_shows(spec)
    tip = spec.tip if turns and not waiting else None
    return paint_pane(
        step=spec.step,
        turns=turns,
        pending=waiting,
        tip=tip,
        suggestions=spec.show_suggestions,
        field_key=spec.input_key,
        scripted=spec.question,
        empty=spec.empty_text,
    )


def _queue_send_and_rerun(sent: str | None) -> None:
    """Queue Send, then rerun this fragment. An empty Send does nothing."""
    if not sent:
        return
    queue_question(st.session_state, sent)
    _rerun_fragment_or_page()


def _answers_this_pane_shows(spec: PaneSpec) -> list[tuple[str, dict]]:
    """The replies this pane shows. A prepared step keeps only its own question."""
    if spec.question:
        return [pair for pair in pairs(ALL_ANSWERS) if pair[0] == spec.question][-1:]
    return pairs(spec.since)


def _rerun_fragment_or_page() -> None:
    """Stay inside the pane fragment. A full script run still reruns the page."""
    ctx = get_script_run_ctx()
    if ctx is not None and ctx.fragment_ids_this_run:
        st.rerun(scope="fragment")
    st.rerun()
