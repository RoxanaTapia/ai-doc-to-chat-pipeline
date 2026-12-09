"""Step 3: the answer, and the document opened on the cited page."""

from __future__ import annotations

import streamlit as st

from answer import answer_question
from answer.cite import paint_idle_answers
from document.page import render_document
from document.viewer import render_pdf_viewer
from question.form import render_ask_form
from setup.session_keys import MESSAGES, PAGE_CHECKED
from setup.settings import DemoSettings
from shared.models import PageSlots

from .state import TRY, go_to


def render_check_step(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """The reply and the page that proves it.

    Story: the document opens only now, already scrolled to the cited page.
    Steps: mark that page, paint the two panes, then one button to continue.
    Downstream: the button opens the question the sample cannot answer.
    """
    _open_cited_page()
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)
    st.title("Check the page")
    doc = render_document(settings=settings, show_sidebar=show_sidebar)
    viewer, chat = st.columns([5, 6], gap="large")
    with viewer:
        render_pdf_viewer()
    with chat:
        ask = render_ask_form(
            chat_ready=doc.chat_ready,
            uploaded_file=doc.uploaded_file,
            resolved_upload=doc.resolved_upload,
            show_privacy=True,
            ask_primary=False,
            show_chips=True,
        )
        slots = PageSlots(status=doc.status_slot, chips=ask.chip_slot, answers=ask.answers_slot)
        answer_question(
            query=ask.query,
            chat_ready=doc.chat_ready,
            uploaded_file=doc.uploaded_file,
            settings=settings,
            slots=slots,
        )
        paint_idle_answers(answers_slot=slots.answers, status_slot=slots.status, query=ask.query)
        # Step 1: the only filled button on this screen.
        if st.button("Try one it can't answer", key="step_next_check", type="primary"):
            go_to(TRY)
            st.rerun()


def _open_cited_page() -> None:
    """Select the newest cited page so the pane can scroll to the marked passage."""
    # Step 1: the newest reply that names a page.
    for message in reversed(list(st.session_state.get(MESSAGES) or [])):
        if message.get("role") != "assistant":
            continue
        sources = list(message.get("sources") or [])
        if not sources:
            continue
        source = sources[0]
        st.session_state["cited_page_number"] = source.get("page")
        st.session_state["cited_page_quote"] = source.get("quote") or source.get("preview") or ""
        st.session_state[PAGE_CHECKED] = True
        return
    st.session_state[PAGE_CHECKED] = True
