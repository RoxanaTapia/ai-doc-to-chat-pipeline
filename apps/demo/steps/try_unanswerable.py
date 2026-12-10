"""Step 3: a question the sample does not answer."""

from __future__ import annotations

import streamlit as st

from setup.settings import DemoSettings
from shared.page_copy import STARTER_CHIPS

from .chat import render_scripted_chat
from .panes import clear_highlight
from .state import TRY

_INTRO = "Ask something not in the document."


def render_try_step(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """Suggest the off-topic question, then show only that reply.

    Story: a penalty fee is not in the sample, and no page is marked.
    Steps: the intro, the prefilled box, then the same card as the other answers.
    Downstream: Your turn opens with a fresh page.
    """
    question = STARTER_CHIPS[2]["question"]
    clear_highlight(close_sheet=True)
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)
    render_scripted_chat(
        settings=settings,
        show_sidebar=show_sidebar,
        step=TRY,
        question=question,
        intro=_INTRO,
        tip=None,
        field_key="try_box_script",
        highlight="clear",
    )
