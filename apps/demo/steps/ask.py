"""Step 2: one ready-made question and one Ask button."""

from __future__ import annotations

import streamlit as st

from setup.settings import DemoSettings
from shared.page_copy import CLIENT_COPY, STARTER_CHIPS

from .panes import clear_highlight, render_split
from .scripted import advance_if_answered, queue_scripted, run_queued_lookup
from .state import CHECK


def render_ask_step(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """One question. No box, no chips, no model menu.

    Story: the visitor asks how long the agreement lasts.
    Steps: show the card, run a queued look-up, then move to the page.
    Downstream: the page step shows the answer. The highlight waits for a click.
    """
    question = STARTER_CHIPS[0]["question"]
    advance_if_answered(question)
    clear_highlight(close_sheet=True)
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)
    with st.container(key="tour_prep"):
        run_queued_lookup(settings=settings, show_sidebar=show_sidebar)

    def _body() -> None:
        st.markdown(
            '<p class="app-step-intro">Say you often wonder how long the agreement lasts.</p>',
            unsafe_allow_html=True,
        )
        st.markdown(f'<p class="app-script-q">{question}</p>', unsafe_allow_html=True)
        st.markdown(
            f'<p class="app-privacy-line">🔒 {CLIENT_COPY["privacy_one_liner"]}</p>',
            unsafe_allow_html=True,
        )

    def _action() -> None:
        # Step 1: the only filled button, pinned under the question.
        if st.button("Ask →", key="script_ask_term", type="primary"):
            queue_scripted(question, then_step=CHECK)
            st.rerun()

    render_split(_body, _action)
