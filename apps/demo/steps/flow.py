"""The six steps, in order. Only the current step's content is on screen."""

from __future__ import annotations

import html
import os

import streamlit as st

from answer.cite import seed_capture_storyboard
from document.page import render_document
from setup.settings import DemoSettings
from shared.page_chrome import _inject_demo_styles, request_is_operator
from shared.page_copy import PROGRESS_STEPS

from .ask import render_ask_step
from .check_page import render_check_step
from .done import render_done_step
from .state import ASK, CHECK, DONE, STORY, TRY, YOURS, current_step, furthest_step, go_to
from .story import render_story_step
from .try_unanswerable import render_try_step
from .your_turn import render_your_turn


def render_guided_demo(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """One step at a time, ending with the tool left open.

    Story: the stepper is the tour. A click moves it, and a finished step can be reopened.
    Steps: the story, the question, the cited page, then the question the sample cannot answer.
    Downstream: each step file paints only its own content.
    """
    _open_tool_for_stub_tests()
    _inject_demo_styles(hide_sidebar=not show_sidebar)
    seed_capture_storyboard()
    _render_stepper()
    step = current_step()
    # Step 1: the story. Nothing else from the tool is open.
    if step == STORY:
        if show_sidebar or request_is_operator():
            render_document(settings=settings, show_sidebar=show_sidebar)
        render_story_step()
        return
    # Step 2: the questions and the input row.
    if step == ASK:
        render_ask_step(settings=settings, show_sidebar=show_sidebar)
        return
    # Step 3: the answer and the cited page.
    if step == CHECK:
        render_check_step(settings=settings, show_sidebar=show_sidebar)
        return
    # Step 4: the off-topic question, then the full tool.
    if step == TRY:
        render_try_step(settings=settings, show_sidebar=show_sidebar)
        return
    # Step 5: the tool, left open.
    if step == YOURS:
        render_your_turn(settings=settings, show_sidebar=show_sidebar)
        return
    # Step 6: the close.
    if step == DONE:
        render_done_step(settings=settings, show_sidebar=show_sidebar)


def _open_tool_for_stub_tests() -> None:
    """A stub run may open Your turn with ``?tour=open``. Visitors never send that."""
    if os.getenv("DEMO_STUB_LLM") != "1":
        return
    if st.query_params.get("tour") != "open":
        return
    if current_step() < YOURS:
        go_to(YOURS)


def _render_stepper() -> None:
    """Six labels. A finished earlier step is a button. The rest are text."""
    step = current_step()
    reached = furthest_step()
    # Step 1: one row. A step already opened is a button. The others are text.
    chosen = None
    st.markdown('<div class="app-stepper" hidden></div>', unsafe_allow_html=True)
    columns = st.columns(len(PROGRESS_STEPS))
    for index, label in enumerate(PROGRESS_STEPS, start=1):
        if index == step:
            mark = "current"
        elif index <= reached:
            mark = "done"
        else:
            mark = "waiting"
        with columns[index - 1]:
            if mark == "done":
                # Step 1: a button the same size as the other boxes, with a check.
                if st.button(f"✓ {label}", key=f"step_back_{index}"):
                    chosen = index
            else:
                st.markdown(
                    f'<p class="app-step is-{mark}">{html.escape(label, quote=False)}</p>',
                    unsafe_allow_html=True,
                )
    if chosen is not None:
        go_to(chosen)
        st.rerun()
