"""Step 4: one question the sample cannot answer."""

from __future__ import annotations

import streamlit as st

from answer.cite import paint_one_question
from document.viewer import render_pdf_viewer
from setup.session_keys import MESSAGES
from setup.settings import DemoSettings
from shared.page_copy import STARTER_CHIPS, answered_questions

from .scripted import queue_scripted, run_queued_lookup
from .state import YOURS, go_to


def render_try_step(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """Suggest the off-topic question, then show only that reply.

    Story: the fee is not in the sample, and the earlier highlight goes away.
    Steps: one Ask button, then the refusal, a clear page, and one next button.
    Downstream: Your turn opens the tool.
    """
    question = STARTER_CHIPS[2]["question"]
    answered = question in answered_questions(st.session_state.get(MESSAGES))
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)
    st.title("Try one it can't answer")
    if not answered:
        st.markdown(f'<p class="app-script-q">{question}</p>', unsafe_allow_html=True)
        # Step 1: the only filled button before the reply.
        if st.button("Ask", key="script_ask_fee", type="primary"):
            queue_scripted(question, then_step=None)
            st.rerun()
    run_queued_lookup(settings=settings, show_sidebar=show_sidebar)
    if not answered:
        return
    st.markdown('<div class="app-script-settled" hidden></div>', unsafe_allow_html=True)
    # Step 2: drop the previous highlight. Page 1 stays, with nothing marked.
    st.session_state["highlight_cleared"] = True
    st.session_state["cited_page_number"] = None
    st.session_state["cited_page_quote"] = ""
    viewer, chat = st.columns([5, 6], gap="large")
    with viewer:
        render_pdf_viewer()
    with chat:
        paint_one_question(question)
        if st.button("Next: your turn", key="step_next_try", type="primary"):
            go_to(YOURS)
            st.rerun()
