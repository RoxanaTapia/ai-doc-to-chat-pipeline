"""The one pinned button for the step that is open. The others stay in the page."""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from setup.session_keys import MESSAGES
from shared.page_copy import STARTER_CHIPS, answered_questions

from .scripted import queue_scripted
from .state import ASK, DONE, STORY, TRY, YOURS, go_to, reset_tour


def pin_actions(step: int) -> None:
    """Every step button exists on every run. Only the current one is shown.

    Story: a click has to land on a button that is still in the page.
    Steps: hide the other buttons, and keep Start over until the close.
    Downstream: the visible button is the one for this step.
    """
    asked = answered_questions(st.session_state.get(MESSAGES))
    term_done = STARTER_CHIPS[0]["question"] in asked
    fee_done = STARTER_CHIPS[2]["question"] in asked
    # Step 1: every button, every run. A hidden one keeps the same child count.
    _hold(step == STORY, "Next →", "step_next_story", lambda: go_to(ASK))
    _hold(step == ASK and not term_done, "Ask →", "script_ask_term", _ask_term)
    _hold(step == ASK and term_done, "Next →", "step_next_ask", lambda: go_to(TRY))
    _hold(step == TRY and not fee_done, "Ask →", "script_ask_fee", _ask_fee)
    _hold(step == TRY and fee_done, "Next →", "step_next_try", lambda: go_to(YOURS))
    _hold(step == YOURS, "Finish →", "step_finish", lambda: go_to(DONE))
    if step != DONE:
        render_start_over(show=False)


def render_start_over(*, show: bool) -> None:
    """A quiet link on the close. Hidden on the other steps so the click is kept."""
    with st.container(key="start_over_slot"):
        mark = "app-action-hold" if not show else "app-action-live"
        st.markdown(f'<div class="{mark}" hidden></div>', unsafe_allow_html=True)
        st.button("Start over", key="tour_start_over", on_click=reset_tour)


def _ask_term() -> None:
    """Queue the term question and move on once the reply is stored."""
    queue_scripted(STARTER_CHIPS[0]["question"], then_step=None)


def _ask_fee() -> None:
    """Queue the question the sample does not answer."""
    queue_scripted(STARTER_CHIPS[2]["question"], then_step=None)


def _hold(show: bool, label: str, key: str, action: Callable[[], None]) -> None:
    """One button. Hidden when this is not its step, still present either way."""
    with st.container(key=f"act_{key}"):
        mark = "app-action-hold" if not show else "app-action-live"
        st.markdown(f'<div class="{mark}" hidden></div>', unsafe_allow_html=True)
        st.button(label, key=key, type="primary", on_click=action)
