"""Step 1: the Berlin scene beside a preview of the tour."""

from __future__ import annotations

import html

import streamlit as st

from shared.page_copy import CLIENT_COPY, STARTER_CHIPS

from .actions import pin_actions
from .panes import clear_highlight, render_split
from .state import STORY


def render_story_step() -> None:
    """The scene and a still preview. The document opens on the next step.

    Story: a partner email is waiting, and the visitor knows what to ask.
    Steps: the preview fills the left pane, the note fills the right.
    Downstream: Start the tour opens the one ready-made question.
    """
    clear_highlight(close_sheet=True)
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)

    def _body() -> None:
        chips = "".join(
            f'<span class="app-care__chip">{html.escape(step["question"])}</span>'
            for step in STARTER_CHIPS
        )
        st.markdown('<div class="app-story" hidden></div>', unsafe_allow_html=True)
        st.markdown(
            f'<p class="app-hero__kicker">{html.escape(CLIENT_COPY["hero_kicker"])}</p>',
            unsafe_allow_html=True,
        )
        st.title(CLIENT_COPY["hero_title"])
        st.markdown(
            '<article class="app-mail">'
            '<div class="app-mail__top">'
            '<p class="app-mail__from">New partner</p>'
            '<p class="app-mail__due">Sign by Friday</p>'
            "</div>"
            '<p class="app-mail__subject">NDA for our project</p>'
            '<p class="app-mail__file">Sample_NDA.pdf</p>'
            "</article>",
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p class="app-care__label">What you care about</p>'
            f'<div class="app-care">{chips}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<p class="app-hero__lead">{html.escape(CLIENT_COPY["hero_lead"])}</p>',
            unsafe_allow_html=True,
        )

    render_split(_body, lambda: pin_actions(STORY), preview=True)
