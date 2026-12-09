"""Step 3: a question the sample does not answer."""

from __future__ import annotations

import streamlit as st

from answer.cite import paint_one_question
from setup.session_keys import MESSAGES
from setup.settings import DemoSettings
from shared.page_copy import STARTER_CHIPS, answered_questions, loading_card_html

from .actions import pin_actions
from .panes import clear_highlight, render_split, search_note, you_ask
from .scripted import run_queued_lookup
from .state import TRY


def render_try_step(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """Suggest the off-topic question, then show only that reply.

    Story: a penalty fee is not in the sample, and no page is marked.
    Steps: the same slots before and after Ask. Only the text inside them changes.
    Downstream: Your turn opens with a fresh page.
    """
    question = STARTER_CHIPS[2]["question"]
    answered = question in answered_questions(st.session_state.get(MESSAGES))
    clear_highlight(close_sheet=True)
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)

    def _body() -> None:
        # Step 1: intro, bubble, note, and answer stay in this order on every run.
        intro = st.empty()
        bubble = st.empty()
        note = st.empty()
        intro.markdown(
            '<p class="app-step-intro">Ask something not in the document.</p>',
            unsafe_allow_html=True,
        )
        bubble.markdown(you_ask(question), unsafe_allow_html=True)
        if answered:
            note.markdown(search_note("a penalty fee"), unsafe_allow_html=True)
        else:
            note.markdown('<p class="app-search-note" hidden></p>', unsafe_allow_html=True)
        with st.container(key="script_answer"):
            st.markdown(loading_card_html(), unsafe_allow_html=True)
            slot = st.empty()
            if answered:
                with slot.container():
                    paint_one_question(question)
        st.markdown('<div class="app-script-tail" hidden></div>', unsafe_allow_html=True)

    render_split(_body, lambda: pin_actions(TRY))
    with st.container(key="tour_prep"):
        run_queued_lookup(settings=settings, show_sidebar=show_sidebar)
    marker = "app-script-settled" if answered else "app-script-wait"
    st.markdown(f'<div class="{marker}" hidden></div>', unsafe_allow_html=True)
