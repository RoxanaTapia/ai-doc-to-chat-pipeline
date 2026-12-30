"""The chat shared by Ask, Not in the document, and Your turn."""

from __future__ import annotations

import threading
import time

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from answer.attempt import start_or_resume_attempt
from answer.busy_screen import TypingLine
from answer.cite import append_chat_message, save_answer_and_repaint
from answer.look_up import look_up
from document.page import render_document
from question.form import finish_ask
from question.queue import queue_question, user_turn_open
from setup.dev_switches import hold_scripted_wait
from setup.session_keys import (
    DOC_STATUS,
    MESSAGES,
    QUEUED_QUESTION,
    YOUR_TURN_FLOOR,
)
from setup.settings import DemoSettings
from shared.models import PageSlots
from shared.page_lines import answered_questions

from .chat_input import still_open
from .chat_pane import paint_pane
from .highlight import cite_question, clear_highlight, highlight_latest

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
    """One prefilled question. Send is the only way to ask it."""
    _settle_status()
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
    """Your turn. Suggestions are a list, not buttons."""
    _settle_status()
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

    Next stays outside, so a step change still reruns the script.
    """
    _sync_page(highlight, scripted or "", floor)
    pending = _pending(scripted, floor=floor)
    if scripted:
        turns = [pair for pair in _pairs(0) if pair[0] == scripted][-1:]
    else:
        turns = _pairs(floor)
    sent = paint_pane(
        step=step,
        turns=turns,
        pending=pending,
        tip=tip if turns and not pending else None,
        suggestions=suggestions,
        field_key=field_key,
        scripted=scripted,
        empty=intro,
    )
    if sent:
        queue_question(st.session_state, sent)
        _rerun_fragment_or_app()
    run_lookup(settings=settings, show_sidebar=show_sidebar, only=scripted, floor=floor)


def _rerun_fragment_or_app() -> None:
    """Stay inside the pane fragment. A full script run still reruns the page."""
    ctx = get_script_run_ctx()
    if ctx is not None and ctx.fragment_ids_this_run:
        st.rerun(scope="fragment")
    st.rerun()


def _sync_page(highlight: str, question: str, floor: int) -> None:
    """Mark the cited page before the viewer paints, including on a fragment rerun."""
    if highlight == "clear":
        clear_highlight(close_sheet=True)
        return
    if highlight == "latest":
        highlight_latest(floor)
        return
    if question and question in answered_questions(st.session_state.get(MESSAGES)):
        cite_question(question)
        return
    cite_question("")


def run_lookup(
    *,
    settings: DemoSettings,
    show_sidebar: bool,
    only: str | None,
    floor: int,
) -> None:
    """Look up the queued question without painting any other step."""
    question = (st.session_state.get(QUEUED_QUESTION) or "").strip()
    if not question:
        return
    if only and question != only:
        return
    if not still_open(question, floor):
        finish_ask(question)
        return
    # The smoke server holds this beat so the typing bubble can be measured.
    hold_scripted_wait()
    with st.container(key="tour_prep"):
        doc = render_document(settings=settings, show_sidebar=show_sidebar)
        if not doc.chat_ready:
            return
        if not user_turn_open(st.session_state[MESSAGES], question):
            append_chat_message("user", question)
        attempt = start_or_resume_attempt(question)
        started = time.perf_counter()
        looked_up = look_up(attempt, settings=settings, total_start=started)
        typing = TypingLine(
            timer_placeholder=st.empty(),
            typing_slot=st.empty(),
            stop_timer=threading.Event(),
            script_ctx=get_script_run_ctx(),
            started=started,
        )
        slots = PageSlots(status=doc.status_slot, chips=st.empty(), answers=st.empty())
        save_answer_and_repaint(
            looked_up,
            question=question,
            total_ms=typing.elapsed_ms(),
            typing=typing,
            slots=slots,
            settings=settings,
        )


def _pending(only: str | None, *, floor: int) -> str | None:
    question = (st.session_state.get(QUEUED_QUESTION) or "").strip()
    if not question or not still_open(question, floor):
        return None
    if only and question != only:
        return None
    return question


def _pairs(floor: int) -> list[tuple[str, dict]]:
    question = ""
    turns: list[tuple[str, dict]] = []
    for message in list(st.session_state.get(MESSAGES) or [])[floor:]:
        if message.get("role") == "user":
            question = str(message.get("content") or "")
            continue
        if message.get("role") != "assistant":
            continue
        asked = question or str(message.get("for_question") or "")
        turns.append((asked, message))
        question = ""
    return turns


def _settle_status() -> None:
    if st.session_state.get(DOC_STATUS) != "answering":
        return
    if (st.session_state.get(QUEUED_QUESTION) or "").strip():
        return
    st.session_state[DOC_STATUS] = "ready"
