"""The one pinned button for the step that is open. The others stay in the page."""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from setup.session_keys import MESSAGES, YOUR_TURN_FLOOR
from tour.copy.page_copy import STARTER_CHIPS
from tour.copy.page_lines import answered_questions
from tour.steps.state import ASK, DONE, STORY, TRY, YOURS, go_to


def pin_actions(step: int) -> None:
    """Every step button exists on every run. Only the current one is shown.

    Story: a click has to land on a button that is still in the page.
    Steps: hide the other buttons. Restart tour lives on the close.
    Downstream: the visible button is the one for this step.
    """
    asked = answered_questions(st.session_state.get(MESSAGES))
    # Step 1: every button, every run. A hidden one keeps the same child count.
    _hold(step == STORY, "Start the tour →", "step_next_story", lambda: go_to(ASK))
    _hold_next(
        show=step == ASK,
        key="step_next_ask",
        done=STARTER_CHIPS[0]["question"] in asked,
        go=TRY,
    )
    _hold_next(
        show=step == TRY,
        key="step_next_try",
        done=STARTER_CHIPS[2]["question"] in asked,
        go=YOURS,
    )
    yours_done = _yours_has_answer()
    _hold(
        step == YOURS,
        "Finish tour →",
        "step_finish",
        lambda: go_to(DONE),
        disabled=not yours_done,
        hint=None if yours_done else "Ask a question first",
    )


def _hold_next(*, show: bool, key: str, done: bool, go: int) -> None:
    """Next stays disabled until this step's question has an answer."""
    _hold(
        show,
        "Next →",
        key,
        lambda: go_to(go),
        disabled=not done,
        hint=None if done else "Ask first to continue",
    )


def _hold(
    show: bool,
    label: str,
    key: str,
    action: Callable[[], None],
    *,
    disabled: bool = False,
    hint: str | None = None,
) -> None:
    """One button. Hidden when this is not its step, still present either way."""
    with st.container(key=f"act_{key}"):
        mark = "app-action-hold" if not show else "app-action-live"
        st.markdown(f'<div class="{mark}" hidden></div>', unsafe_allow_html=True)
        # A step change has to rerun the whole page, even from inside a fragment.
        st.button(
            label,
            key=key,
            type="primary",
            on_click=_leave_step,
            args=(action,),
            disabled=disabled,
            help=hint,
        )


def _yours_has_answer() -> bool:
    """True once Your turn has at least one answer. Earlier steps do not count."""
    if YOUR_TURN_FLOOR not in st.session_state:
        return False
    floor = int(st.session_state.get(YOUR_TURN_FLOOR) or 0)
    for message in list(st.session_state.get(MESSAGES) or [])[floor:]:
        if message.get("role") == "assistant" and str(message.get("content") or "").strip():
            return True
    return False


def _leave_step(action: Callable[[], None]) -> None:
    """Apply the step change, then rerun the whole page."""
    action()
    st.rerun()
