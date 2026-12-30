"""Hidden marks the page script and the tests look for.

The HTML stays exact. A class or a data attribute change would miss those checks.
"""

from __future__ import annotations

import streamlit as st


def mark_tour_step(step: int) -> None:
    """The step that is about to paint."""
    st.markdown(
        f'<div class="app-tour-step" data-tour-step="{step}" hidden></div>',
        unsafe_allow_html=True,
    )


def mark_step_painted(step: int) -> None:
    """The step whose cards have finished painting."""
    st.markdown(
        f'<div class="app-step-painted" data-step-painted="{step}" hidden></div>',
        unsafe_allow_html=True,
    )


def mark_later_step() -> None:
    """A step after the story. The heading styles key off this mark."""
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)


def mark_step_count(step: int, count: int) -> None:
    """The stepper caption, plus the hidden stepper mark."""
    st.markdown(
        f'<p class="app-step-count">Step {step} of {count}</p>'
        '<div class="app-stepper" hidden></div>',
        unsafe_allow_html=True,
    )
