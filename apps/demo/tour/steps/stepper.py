"""Five labels. A step already opened stays clickable."""

from __future__ import annotations

import html

import streamlit as st

from tour.copy.page_copy import PROGRESS_STEPS
from tour.steps.markers import mark_step_count
from tour.steps.state import current_step, furthest_step, reopen


def render_stepper() -> None:
    """The count, then one control per step.

    Story: a finished step stays a place the visitor can return to.
    Steps: the caption, then a button for each step already opened.
    Downstream: a click reopens that step and puts its script back.
    """
    step = current_step()
    reached = furthest_step()
    count = len(PROGRESS_STEPS)
    # Step 1: the caption the visitor reads, and the hidden stepper mark.
    mark_step_count(step, count)
    columns = st.columns(len(PROGRESS_STEPS))
    # Step 2: a reached step is a button. A later step is a waiting label.
    for index, label in enumerate(PROGRESS_STEPS, start=1):
        with columns[index - 1]:
            _paint_step(index, label, step=step, reached=reached)


def _paint_step(index: int, label: str, *, step: int, reached: int) -> None:
    """One stepper cell. The current step is primary. A later step waits."""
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
        return
    st.markdown(
        f'<p class="app-step is-waiting">{html.escape(label, quote=False)}</p>',
        unsafe_allow_html=True,
    )
