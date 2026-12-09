"""Step 2: one question. Ask shows the answer and the cited page."""

from __future__ import annotations

import streamlit as st

from answer.cite import paint_one_question
from setup.session_keys import MESSAGES
from setup.settings import DemoSettings
from shared.page_copy import (
    STARTER_CHIPS,
    answered_questions,
    loading_card_html,
    privacy_line_html,
)

from .actions import pin_actions
from .panes import cite_question, render_split, you_ask
from .scripted import run_queued_lookup
from .state import ASK

_HINT = "Tip: click the page reference anytime to jump back to the source."


def render_ask_step(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """One question. The answer and the cited page appear together.

    Story: the visitor asks how long the agreement lasts.
    Steps: the same slots before and after Ask, then the highlighted page.
    Downstream: Next opens the question the sample does not answer.
    """
    question = STARTER_CHIPS[0]["question"]
    answered = question in answered_questions(st.session_state.get(MESSAGES))
    if answered:
        cite_question(question)
    else:
        cite_question("")
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)

    def _body() -> None:
        # Step 1: four stable slots. Ask fills the last two. It does not add widgets.
        intro = st.empty()
        bubble = st.empty()
        hint = st.empty()
        intro.markdown(
            '<p class="app-step-intro">Say you often wonder how long the agreement lasts.</p>',
            unsafe_allow_html=True,
        )
        bubble.markdown(you_ask(question), unsafe_allow_html=True)
        if answered:
            hint.markdown(f'<p class="app-step-intro">{_HINT}</p>', unsafe_allow_html=True)
        else:
            hint.markdown('<p class="app-step-intro"></p>', unsafe_allow_html=True)
        with st.container(key="script_answer"):
            st.markdown(loading_card_html(), unsafe_allow_html=True)
            slot = st.empty()
            if answered:
                with slot.container():
                    paint_one_question(question)
        st.markdown(privacy_line_html(), unsafe_allow_html=True)

    render_split(_body, lambda: pin_actions(ASK))
    with st.container(key="tour_prep"):
        run_queued_lookup(settings=settings, show_sidebar=show_sidebar)
