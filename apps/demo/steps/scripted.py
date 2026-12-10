"""Shared helpers for the two scripted questions."""

from __future__ import annotations

import streamlit as st

from answer import answer_question
from document.page import render_document
from question.form import render_ask_form
from question.queue import queue_question
from setup.session_keys import DEMO_ADVANCE, DOC_STATUS, MESSAGES, QUEUED_QUESTION
from setup.settings import DemoSettings
from shared.models import PageSlots
from shared.page_copy import answered_questions

from .state import go_to


def queue_scripted(question: str, *, then_step: int | None) -> None:
    """Queue one ready-made question and remember which step comes next."""
    queue_question(st.session_state, question)
    if then_step:
        st.session_state[DEMO_ADVANCE] = then_step


def advance_if_answered(question: str) -> None:
    """Leave this step once the scripted question has a stored reply."""
    nxt = st.session_state.get(DEMO_ADVANCE)
    if not isinstance(nxt, int):
        return
    if question not in answered_questions(st.session_state.get(MESSAGES)):
        return
    st.session_state[DEMO_ADVANCE] = False
    go_to(nxt)
    st.rerun()


def run_queued_lookup(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """Look up a queued question without painting the free-form box.

    Story: the scripted steps have one button, not a text field.
    Steps: keep the index warm, take the queue, then run the answer.
    Downstream: the next step paints the card.
    """
    # A finished scripted question must not leave the busy line on screen.
    busy = st.session_state.get(DOC_STATUS) == "answering"
    if busy and not st.session_state.get(QUEUED_QUESTION):
        st.session_state[DOC_STATUS] = "ready"
    doc = render_document(settings=settings, show_sidebar=show_sidebar)
    ask = render_ask_form(
        chat_ready=doc.chat_ready,
        uploaded_file=doc.uploaded_file,
        resolved_upload=doc.resolved_upload,
        show_chips=False,
        show_input=False,
        show_privacy=False,
    )
    slots = PageSlots(status=doc.status_slot, chips=ask.chip_slot, answers=ask.answers_slot)
    answer_question(
        query=ask.query,
        chat_ready=doc.chat_ready,
        uploaded_file=doc.uploaded_file,
        settings=settings,
        slots=slots,
    )
