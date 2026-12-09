"""Step 1: the Berlin scene beside page 1 of the sample."""

from __future__ import annotations

import html

import streamlit as st

from shared.page_copy import CLIENT_COPY

from .panes import clear_highlight, render_split
from .state import ASK, go_to


def render_story_step() -> None:
    """The scene and a still card. The document opens on the next step.

    Story: the visitor reads the Friday NDA before the sample pages appear.
    Steps: three rows on the left, the words and Next on the right.
    Downstream: the button opens the one ready-made question.
    """
    clear_highlight(close_sheet=True)
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)

    def _body() -> None:
        st.markdown(
            f'<p class="app-hero__kicker">{html.escape(CLIENT_COPY["hero_kicker"])}</p>',
            unsafe_allow_html=True,
        )
        st.title(CLIENT_COPY["hero_title"])
        st.markdown(
            f'<p class="app-hero__lead">{html.escape(CLIENT_COPY["hero_lead"])}</p>',
            unsafe_allow_html=True,
        )

    def _action() -> None:
        # Step 1: the only filled button, pinned under the story.
        if st.button("Next →", key="step_next_story", type="primary"):
            go_to(ASK)
            st.rerun()

    render_split(_body, _action, preview=True)
