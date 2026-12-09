"""Step 1: the Berlin scene beside page 1 of the sample."""

from __future__ import annotations

import html

import streamlit as st

from shared.page_copy import CLIENT_COPY

from .panes import clear_highlight, render_split
from .state import ASK, go_to


def render_story_step() -> None:
    """The scene and page 1. No drawing, and no highlight.

    Story: the visitor reads the Friday NDA with the sample already open.
    Steps: the words on the right, and Next under them.
    Downstream: the button opens the one ready-made question.
    """
    clear_highlight(close_sheet=True)
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)

    def _right() -> None:
        st.markdown(
            f'<p class="app-hero__kicker">{html.escape(CLIENT_COPY["hero_kicker"])}</p>',
            unsafe_allow_html=True,
        )
        st.title(CLIENT_COPY["hero_title"])
        st.markdown(
            f'<p class="app-hero__lead">{html.escape(CLIENT_COPY["hero_lead"])}</p>',
            unsafe_allow_html=True,
        )
        # Step 1: the only filled button, under the story text.
        if st.button("Next →", key="step_next_story", type="primary"):
            go_to(ASK)
            st.rerun()

    render_split(_right, caption="This is the sample NDA")
