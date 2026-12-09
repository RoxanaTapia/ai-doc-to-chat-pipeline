"""Step 5: the tool as a visitor would use it after the tour."""

from __future__ import annotations

import streamlit as st

from answer import answer_question
from answer.cite import paint_idle_answers
from document.page import render_document
from document.viewer import render_pdf_viewer
from question.form import render_ask_form
from setup.session_keys import MESSAGES
from setup.settings import DemoSettings
from shared.models import PageSlots
from shared.page_chrome import render_side_card


def render_your_turn(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """The installed tool: a box, three common questions, and the open page.

    Story: the tour is over. The visitor types or picks a question.
    Steps: the document, the box, the chips, the history, then the side card.
    Downstream: a page badge highlights only the answer the visitor has open.
    """
    _highlight_selected()
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)
    st.title("Your turn")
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
            ask_primary=True,
            show_chips=True,
            input_first=True,
            model_as_text=True,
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
    render_side_card()


def _highlight_selected() -> None:
    """Highlight the newest answer that names a page. A refusal clears the mark."""
    # Step 1: walk from the newest reply.
    for message in reversed(list(st.session_state.get(MESSAGES) or [])):
        if message.get("role") != "assistant":
            continue
        sources = list(message.get("sources") or [])
        if not sources:
            st.session_state["highlight_cleared"] = True
            st.session_state["cited_page_number"] = None
            st.session_state["cited_page_quote"] = ""
            return
        source = sources[0]
        st.session_state["highlight_cleared"] = False
        st.session_state["cited_page_number"] = source.get("page")
        st.session_state["cited_page_quote"] = source.get("quote") or source.get("preview") or ""
        return
