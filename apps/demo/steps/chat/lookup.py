"""Look up the queued question without painting any other step."""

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
from question.queue import user_turn_open
from setup.dev_switches import hold_scripted_wait
from setup.session_keys import MESSAGES, QUEUED_QUESTION
from setup.settings import DemoSettings
from shared.models import PageSlots
from steps.chat.input import still_open


def run_lookup(
    *,
    settings: DemoSettings,
    show_sidebar: bool,
    only: str | None,
    floor: int,
) -> None:
    """Look up the queued question without painting any other step.

    Story: Send already queued the question. This run finds the page and writes the answer.
    Steps: skip a question that is not this pane's, then retrieve, then store the reply.
    Downstream: the next fragment pass paints the answer bubble.
    """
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
