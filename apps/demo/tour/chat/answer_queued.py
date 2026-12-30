"""Look up the queued question without painting any other step.

Story: Send already queued the question on the previous fragment pass.
This pass finds the page and writes the answer. The next paint shows the bubble.
"""

from __future__ import annotations

import threading
import time

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from ask.answer_once import finish_ask, start_or_resume_attempt, user_turn_open
from ask.look_up import look_up
from ask.models import PageSlots
from document.prepare import render_document
from setup.dev_switches import hold_scripted_wait
from setup.session import MESSAGES, QUEUED_QUESTION
from setup.settings import DemoSettings
from tour.answer_card import append_chat_message
from tour.answer_card.timing import TypingLine
from tour.chat.input import still_open
from tour.chat.save_reply import save_answer_and_repaint


def run_lookup(
    *,
    settings: DemoSettings,
    only_question: str | None,
    since: int,
) -> None:
    """Look up the queued question without painting any other step.

    Story: Send already queued the question. This run finds the page and writes the answer.
    Steps: skip a question that is not this pane's, then retrieve, then store the reply.
    Downstream: the next fragment pass paints the answer bubble.
    """
    # Step 1: only the queued question this pane owns.
    question = _queued_for_pane(only_question=only_question, since=since)
    if not question:
        return
    # Step 2: the smoke server holds this beat so the typing bubble can be measured.
    hold_scripted_wait()
    # Step 3: retrieve and store, without painting any other step.
    _look_up_and_store(question, settings=settings)


def _queued_for_pane(*, only_question: str | None, since: int) -> str | None:
    """The queued question this pane should look up, or None to skip."""
    question = (st.session_state.get(QUEUED_QUESTION) or "").strip()
    if not question:
        return None
    if only_question and question != only_question:
        return None
    if not still_open(question, since):
        finish_ask(question)
        return None
    return question


def _look_up_and_store(
    question: str,
    *,
    settings: DemoSettings,
) -> None:
    """Retrieve the page, then store the reply. The typing line covers the wait.

    Story: one queued question becomes one stored reply.
    Steps: ready document, open user turn, look up, then save.
    Downstream: save_answer_and_repaint writes the card and reruns.
    """
    with st.container(key="tour_prep"):
        # Step 1: the document must be ready to search.
        doc = render_document(settings=settings)
        if not doc.chat_ready:
            return
        # Step 2: the user turn, unless a rerun already stored it.
        if not user_turn_open(st.session_state[MESSAGES], question):
            append_chat_message("user", question)
        # Step 3: retrieve and generate.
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
        # Step 4: store the reply and rerun so the bubble can paint.
        save_answer_and_repaint(
            looked_up,
            question=question,
            total_ms=typing.elapsed_ms(),
            typing=typing,
            slots=slots,
            settings=settings,
        )
