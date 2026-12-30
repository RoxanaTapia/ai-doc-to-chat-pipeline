"""Step 4: a chat of this session's questions. Finish opens the close."""

from __future__ import annotations

import streamlit as st

from setup.session_keys import MESSAGES, YOUR_TURN_FLOOR
from setup.settings import DemoSettings
from steps.chat.chat import render_open_chat
from steps.tour.markers import mark_later_step
from steps.tour.state import YOURS


def render_your_turn(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """A chat. Only Send, Enter, and a suggestion ask a question.

    Story: earlier tour answers stay out of this pane.
    Steps: remember the floor, mark the later step, then paint the open chat.
    Downstream: Finish tour opens the closing card.
    """
    # Step 1: the first visit marks where the tour answers end.
    _remember_floor()
    # Step 2: the later-step mark.
    mark_later_step()
    # Step 3: the open chat.
    render_open_chat(settings=settings, show_sidebar=show_sidebar, step=YOURS)


def _remember_floor() -> None:
    """The first visit marks where the tour answers end."""
    if YOUR_TURN_FLOOR not in st.session_state:
        st.session_state[YOUR_TURN_FLOOR] = len(st.session_state.get(MESSAGES) or [])
