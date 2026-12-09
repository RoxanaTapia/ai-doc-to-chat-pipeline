"""Step 1: the Berlin scene, and one button under the words."""

from __future__ import annotations

import html

import streamlit as st

from shared.page_chrome import _STORY_PICTURE
from shared.page_copy import CLIENT_COPY

from .state import ASK, go_to


def render_story_step() -> None:
    """The scene only. The document and the question box stay closed.

    Story: the visitor reads the Friday NDA before any tool appears.
    Steps: the drawing on the left, the words and the button on the right.
    Downstream: the button opens the one ready-made question.
    """
    picture, words = st.columns([1, 2.4], gap="medium")
    with picture:
        st.markdown(_STORY_PICTURE, unsafe_allow_html=True)
    with words:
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
        if st.button("Next: ask a question", key="step_next_story", type="primary"):
            go_to(ASK)
            st.rerun()
