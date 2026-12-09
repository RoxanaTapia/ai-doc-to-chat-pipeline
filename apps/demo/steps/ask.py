"""Step 2: one question. Send shows the answer and the cited page."""

from __future__ import annotations

import streamlit as st

from setup.session_keys import MESSAGES
from setup.settings import DemoSettings
from shared.page_copy import STARTER_CHIPS, answered_questions

from .chat import render_scripted_chat
from .panes import cite_question
from .state import ASK

_INTRO = "Say you often wonder how long the agreement lasts."
_TIP = "Tip: click the page reference anytime to jump back to the source."


def render_ask_step(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """One question, already in the box. Send reveals the page.

    Story: the visitor asks how long the agreement lasts.
    Steps: the intro, the chat, then the highlighted page.
    Downstream: Next opens the question the sample does not answer.
    """
    question = STARTER_CHIPS[0]["question"]
    answered = question in answered_questions(st.session_state.get(MESSAGES))
    if answered:
        cite_question(question)
    else:
        cite_question("")
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)
    render_scripted_chat(
        settings=settings,
        show_sidebar=show_sidebar,
        step=ASK,
        question=question,
        intro=_INTRO,
        tip=_TIP,
        field_key="ask_box_script",
    )
