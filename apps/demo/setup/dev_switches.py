"""Switches for tests and stills. A visitor session never sets them.

``?tour=open`` with ``DEMO_STUB_LLM=1`` opens Your turn.
``DEMO_HOLD_WAIT=1`` pauses before a scripted look-up.
``DEMO_CAPTURE_STORYBOARD=1`` paints canned answers for stills.
"""

from __future__ import annotations

import os
import time

import streamlit as st

from setup.settings import env_bool


def open_your_turn_for_stub() -> None:
    """A stub run may open Your turn with ``?tour=open``.

    Story: a capture or a stub can skip the scripted steps.
    Steps: require the stub flag and the query, then open Your turn if needed.
    Downstream: the tour paints Your turn on this visit.
    """
    from steps.tour.state import YOURS, current_step, go_to

    # Step 1: only a stub run with the query.
    if os.getenv("DEMO_STUB_LLM") != "1":
        return
    if st.query_params.get("tour") != "open":
        return
    # Step 2: open Your turn when this visit is still earlier.
    if current_step() < YOURS:
        go_to(YOURS)


def hold_scripted_wait() -> None:
    """Hold the typing beat when a capture is measuring it."""
    if os.getenv("DEMO_HOLD_WAIT") == "1":
        time.sleep(0.6)


def storyboard_requested() -> bool:
    """True when stills should paint the walkthrough answers up front."""
    return env_bool("DEMO_CAPTURE_STORYBOARD", False)
