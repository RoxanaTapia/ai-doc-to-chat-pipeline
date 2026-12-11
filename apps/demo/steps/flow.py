"""The five steps, in order. Only the current step's content is on screen."""

from __future__ import annotations

import html

import streamlit as st

from answer.cite import seed_capture_storyboard
from document.page import render_document
from setup.dev_switches import open_your_turn_for_stub
from setup.session_keys import BENEFITS_PLAYED
from setup.settings import DemoSettings
from shared.page_chrome import inject_demo_styles, request_is_operator
from shared.page_copy import PROGRESS_STEPS

from .ask import render_ask_step
from .done import render_done_step
from .state import (
    ASK,
    DONE,
    STORY,
    TRY,
    YOURS,
    current_step,
    furthest_step,
    reopen,
)
from .story import render_story_step
from .try_unanswerable import render_try_step
from .your_turn import render_your_turn


def render_guided_demo(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """One step at a time, ending with the tool left open.

    Story: the stepper is the tour. A click moves it, and a finished step can be reopened.
    Steps: the story, the question on its page, then the question the sample cannot answer.
    Downstream: each step file paints only its own content.
    """
    open_your_turn_for_stub()
    if current_step() != DONE:
        st.session_state.pop(BENEFITS_PLAYED, None)
    inject_demo_styles(hide_sidebar=not show_sidebar)
    seed_capture_storyboard()
    _render_stepper()
    step = current_step()
    st.markdown(
        f'<div class="app-tour-step" data-tour-step="{step}" hidden></div>',
        unsafe_allow_html=True,
    )
    # Step 1: the story. Nothing else from the tool is open.
    if step == STORY:
        if show_sidebar or request_is_operator():
            render_document(settings=settings, show_sidebar=show_sidebar)
        render_story_step()
    # Step 2: the question, then the answer on the cited page.
    elif step == ASK:
        render_ask_step(settings=settings, show_sidebar=show_sidebar)
    # Step 3: the off-topic question, then the honest miss.
    elif step == TRY:
        render_try_step(settings=settings, show_sidebar=show_sidebar)
    # Step 4: the tool, left open.
    elif step == YOURS:
        render_your_turn(settings=settings, show_sidebar=show_sidebar)
    # Step 5: the close.
    elif step == DONE:
        render_done_step(settings=settings, show_sidebar=show_sidebar)
    # After the cards, so a step change can wait until they have painted.
    st.markdown(
        f'<div class="app-step-painted" data-step-painted="{step}" hidden></div>',
        unsafe_allow_html=True,
    )


def _render_stepper() -> None:
    """Five labels. A step already opened stays clickable."""
    step = current_step()
    reached = furthest_step()
    count = len(PROGRESS_STEPS)
    st.markdown(
        f'<p class="app-step-count">Step {step} of {count}</p>'
        '<div class="app-stepper" hidden></div>',
        unsafe_allow_html=True,
    )
    columns = st.columns(len(PROGRESS_STEPS))
    for index, label in enumerate(PROGRESS_STEPS, start=1):
        with columns[index - 1]:
            if index <= reached:
                title = label if index == step else f"✓ {label}"
                kind = "primary" if index == step else "secondary"
                st.button(
                    title,
                    key=f"step_back_{index}",
                    type=kind,
                    on_click=reopen,
                    args=(index,),
                )
                continue
            st.markdown(
                f'<p class="app-step is-waiting">{html.escape(label, quote=False)}</p>',
                unsafe_allow_html=True,
            )
