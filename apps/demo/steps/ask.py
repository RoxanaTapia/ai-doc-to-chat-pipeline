"""Step 2: the three questions and the input row. The document stays closed."""

from __future__ import annotations

import streamlit as st

from answer import answer_question
from answer.cite import paint_idle_answers
from document.page import render_document
from question.form import render_ask_form
from setup.session_keys import DEMO_ADVANCE, MESSAGES
from setup.settings import DemoSettings
from shared.models import PageSlots
from shared.page_copy import answered_questions

from .state import CHECK, go_to


def render_ask_step(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """Questions and the composer. No page image yet.

    Story: the visitor picks or types one question, and Privacy sits beside that row.
    Steps: keep the index warm, paint the questions, then look the question up.
    Downstream: a stored answer moves the tour to the page step.
    """
    if st.session_state.get(DEMO_ADVANCE) and answered_questions(st.session_state.get(MESSAGES)):
        st.session_state[DEMO_ADVANCE] = False
        go_to(CHECK)
        st.rerun()
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)
    st.title("Ask a question")
    # Step 1: the index and a quiet status line, so the busy line still has a home.
    doc = render_document(settings=settings, show_sidebar=show_sidebar)
    ask = render_ask_form(
        chat_ready=doc.chat_ready,
        uploaded_file=doc.uploaded_file,
        resolved_upload=doc.resolved_upload,
        show_privacy=True,
        ask_primary=True,
    )
    # Step 2: look the question up. The answer itself waits for the next step.
    slots = PageSlots(status=doc.status_slot, chips=ask.chip_slot, answers=ask.answers_slot)
    answer_question(
        query=ask.query,
        chat_ready=doc.chat_ready,
        uploaded_file=doc.uploaded_file,
        settings=settings,
        slots=slots,
    )
    paint_idle_answers(answers_slot=slots.answers, status_slot=slots.status, query=ask.query)
