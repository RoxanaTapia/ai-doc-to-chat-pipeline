"""Which guided step is on screen, and how far the visitor has gone."""

from __future__ import annotations

import streamlit as st

from setup.session_keys import DEMO_FURTHEST, DEMO_STEP

STORY = 1
ASK = 2
CHECK = 3
TRY = 4
YOURS = 5
DONE = 6


def current_step() -> int:
    """The step whose content is on screen. The first visit starts at the story."""
    try:
        step = int(st.session_state.get(DEMO_STEP) or STORY)
    except (TypeError, ValueError):
        step = STORY
    return min(DONE, max(STORY, step))


def furthest_step() -> int:
    """The furthest step the visitor has opened. Earlier ones can be reopened."""
    reached = max(current_step(), int(st.session_state.get(DEMO_FURTHEST) or STORY))
    return min(DONE, reached)


def go_to(step: int) -> None:
    """Show one step. A later step opens only by moving forward from here."""
    # Step 1: remember the furthest point so a finished step stays available.
    target = min(DONE, max(STORY, int(step)))
    st.session_state[DEMO_FURTHEST] = max(furthest_step(), target)
    # Step 2: the visible step.
    st.session_state[DEMO_STEP] = target
