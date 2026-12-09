"""Step 3: the term answer. The page lights up when the badge is clicked."""

from __future__ import annotations

import streamlit as st

from answer.cite import paint_one_question
from setup.settings import DemoSettings
from shared.page_copy import STARTER_CHIPS

from .panes import clear_highlight, render_split
from .scripted import run_queued_lookup
from .state import TRY, go_to


def render_check_step(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """The reply on the right. Page 1 stays plain until the badge is clicked.

    Story: the click on the page reference is the point of this step.
    Steps: paint the one card, then Next.
    Downstream: the viewer highlights only while that badge is open.
    """
    clear_highlight()
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)
    with st.container(key="tour_prep"):
        run_queued_lookup(settings=settings, show_sidebar=show_sidebar)

    def _body() -> None:
        hint = "Click the page reference to see where the answer comes from."
        st.markdown(
            f'<p class="app-step-intro">{hint}</p>',
            unsafe_allow_html=True,
        )
        paint_one_question(STARTER_CHIPS[0]["question"])

    def _action() -> None:
        # Step 1: the only filled button, pinned under the answer.
        if st.button("Next →", key="step_next_check", type="primary"):
            go_to(TRY)
            st.rerun()

    render_split(_body, _action)
