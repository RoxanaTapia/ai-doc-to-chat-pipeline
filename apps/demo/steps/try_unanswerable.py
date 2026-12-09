"""Step 4: a question the sample NDA does not answer."""

from __future__ import annotations

import streamlit as st

from answer.cite import paint_one_question
from setup.session_keys import MESSAGES
from setup.settings import DemoSettings
from shared.page_copy import STARTER_CHIPS, answered_questions

from .panes import clear_highlight, render_split, search_note
from .scripted import queue_scripted, run_queued_lookup
from .state import YOURS, go_to

def render_try_step(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """Suggest the off-topic question, then show only that reply.

    Story: a penalty fee is not in the sample, and no page is marked.
    Steps: Ask first, then the refusal and Next. Only one of those buttons shows.
    Downstream: Your turn opens with a fresh page.
    """
    question = STARTER_CHIPS[2]["question"]
    answered = question in answered_questions(st.session_state.get(MESSAGES))
    clear_highlight(close_sheet=True)
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)
    with st.container(key="tour_prep"):
        run_queued_lookup(settings=settings, show_sidebar=show_sidebar)
    if answered:
        st.markdown('<div class="app-script-settled" hidden></div>', unsafe_allow_html=True)

    def _body() -> None:
        st.markdown(
            '<p class="app-step-intro">Ask something not in the NDA.</p>',
            unsafe_allow_html=True,
        )
        if not answered:
            st.markdown(f'<p class="app-script-q">{question}</p>', unsafe_allow_html=True)
            return
        st.markdown(search_note("a penalty fee"), unsafe_allow_html=True)
        paint_one_question(question)

    def _action() -> None:
        # Step 1: one filled button. Ask first, then Next.
        if not answered:
            if st.button("Ask →", key="script_ask_fee", type="primary"):
                queue_scripted(question, then_step=None)
                st.rerun()
            return
        if st.button("Next →", key="step_next_try", type="primary"):
            go_to(YOURS)
            st.rerun()

    render_split(_body, _action, note=None)
