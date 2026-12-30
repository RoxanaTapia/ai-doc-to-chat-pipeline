"""Which guided step is on screen, and how far the visitor has gone.

Story: the tour moves forward one step at a time, and a finished step can be reopened.
Steps: read the current step, move to a later one, or reopen one already reached.
Downstream: the stepper and the current screen read these numbers.
"""

from __future__ import annotations

import streamlit as st

from setup.dev_switches import stub_llm_on
from setup.session import (
    ASK_BOX,
    ASK_INFLIGHT,
    BENEFITS_PLAYED,
    DEMO_ADVANCE,
    DEMO_FINISHED,
    DEMO_FURTHEST,
    DEMO_STEP,
    EMPTY_ASK_HINT,
    LAST_QUEUED_QUESTION,
    MESSAGES,
    PAGE_CHECKED,
    QUEUED_QUESTION,
    YOUR_TURN_FLOOR,
)
from tour.chat.highlight import clear_highlight

STORY = 1
ASK = 2
TRY = 3
YOURS = 4
DONE = 5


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
    # Step 2: the visible step. A pending skip must not fire on the way back.
    st.session_state[DEMO_STEP] = target
    st.session_state[DEMO_ADVANCE] = None
    _clear_passage()


def reopen(step: int) -> None:
    """Open a step already reached, and put its script back in place.

    Story: a finished step is a place to return to, not a new tour.
    Steps: the highlight, the queue, and a pending skip are cleared.
    Downstream: the step's own button moves forward from there.
    """
    # Step 1: never open a step the visitor has not reached.
    target = min(furthest_step(), max(STORY, int(step)))
    go_to(target)
    # Step 2: drop a look-up that belonged to a later step.
    st.session_state[QUEUED_QUESTION] = None
    st.session_state[ASK_INFLIGHT] = None
    st.session_state[LAST_QUEUED_QUESTION] = None
    if target <= ASK:
        st.session_state[PAGE_CHECKED] = False


def reset_tour() -> None:
    """Back to the story, with the transcript and the script cleared."""
    st.session_state[DEMO_STEP] = STORY
    st.session_state[DEMO_FURTHEST] = STORY
    st.session_state[DEMO_ADVANCE] = None
    st.session_state[DEMO_FINISHED] = False
    st.session_state[MESSAGES] = []
    st.session_state.pop(YOUR_TURN_FLOOR, None)
    st.session_state[QUEUED_QUESTION] = None
    st.session_state[ASK_INFLIGHT] = None
    st.session_state[LAST_QUEUED_QUESTION] = None
    st.session_state[PAGE_CHECKED] = False
    st.session_state[ASK_BOX] = ""
    st.session_state[EMPTY_ASK_HINT] = False
    st.session_state.pop(BENEFITS_PLAYED, None)
    _clear_passage()


def _clear_passage() -> None:
    """Page 1, with no highlight and no open sheet."""
    clear_highlight(close_sheet=True)


def open_your_turn_for_stub() -> None:
    """A stub run may open Your turn with ``?tour=open``.

    Story: a capture or a stub can skip the scripted steps.
    Steps: require the stub flag and the query, then open Your turn if needed.
    Downstream: the tour paints Your turn on this visit.
    """
    # Step 1: only a stub run with the query.
    if not stub_llm_on():
        return
    if st.query_params.get("tour") != "open":
        return
    # Step 2: open Your turn when this visit is still earlier.
    if current_step() < YOURS:
        go_to(YOURS)
