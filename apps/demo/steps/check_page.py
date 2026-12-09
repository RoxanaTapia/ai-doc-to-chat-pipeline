"""Step 3: the term answer, and the document opened on the cited page."""

from __future__ import annotations

import streamlit as st

from answer.cite import paint_one_question
from document.viewer import render_pdf_viewer
from setup.session_keys import MESSAGES, PAGE_CHECKED
from setup.settings import DemoSettings
from shared.page_copy import STARTER_CHIPS

from .scripted import run_queued_lookup
from .state import TRY, go_to


def render_check_step(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """The reply and the page that proves it. Nothing else from the tool.

    Story: the document opens only now, already on the cited page.
    Steps: mark that page, paint the one card, then one button to continue.
    Downstream: the next step asks a question the sample cannot answer.
    """
    _mark_cited_page()
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)
    st.title("Check the page")
    run_queued_lookup(settings=settings, show_sidebar=show_sidebar)
    viewer, chat = st.columns([5, 6], gap="large")
    with viewer:
        render_pdf_viewer()
    with chat:
        paint_one_question(STARTER_CHIPS[0]["question"])
        # Step 1: the only filled button on this screen.
        if st.button("Next: try one it can't answer", key="step_next_check", type="primary"):
            go_to(TRY)
            st.rerun()


def _mark_cited_page() -> None:
    """Select the term answer's page so the pane can scroll to the passage."""
    question = STARTER_CHIPS[0]["question"]
    # Step 1: the reply for this scripted question.
    pending_user = None
    for message in st.session_state.get(MESSAGES) or []:
        if message.get("role") == "user" and message.get("content") == question:
            pending_user = True
        if not pending_user or message.get("role") != "assistant":
            continue
        sources = list(message.get("sources") or [])
        pending_user = False
        if not sources:
            continue
        source = sources[0]
        st.session_state["cited_page_number"] = source.get("page")
        st.session_state["cited_page_quote"] = source.get("quote") or source.get("preview") or ""
        st.session_state["highlight_cleared"] = False
        st.session_state[PAGE_CHECKED] = True
        return
    st.session_state[PAGE_CHECKED] = True
