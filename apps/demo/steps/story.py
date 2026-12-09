"""Step 1: the Berlin scene beside a short preview of the tour."""

from __future__ import annotations

import html

import streamlit as st

from shared.page_copy import CLIENT_COPY

from .actions import pin_actions
from .panes import clear_highlight, render_split
from .state import STORY


def render_story_step() -> None:
    """The scene and three steps. The document opens on the next step.

    Story: a partner needs an answer before Friday.
    Steps: the rows sit in the left pane, the note sits in the right.
    Downstream: Start the tour opens the one ready-made question.
    """
    clear_highlight(close_sheet=True)
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)

    def _body() -> None:
        st.markdown('<div class="app-story" hidden></div>', unsafe_allow_html=True)
        st.markdown(
            f'<p class="app-hero__kicker">{html.escape(CLIENT_COPY["hero_kicker"])}</p>',
            unsafe_allow_html=True,
        )
        st.title(CLIENT_COPY["hero_title"])
        st.markdown(
            f'<p class="app-hero__lead">{html.escape(CLIENT_COPY["hero_lead"])}</p>',
            unsafe_allow_html=True,
        )

    render_split(_body, lambda: pin_actions(STORY), preview=True)
