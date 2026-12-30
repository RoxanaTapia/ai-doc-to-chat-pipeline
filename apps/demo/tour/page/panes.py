"""The two panes shared by every step. The document is always on the left."""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from tour.document.viewer import render_pdf_viewer

PANE_SCROLL_PX = 420


def pane_columns():
    """The same two columns on every step. The left edge does not jump."""
    return st.columns([5, 6], gap="medium")


def render_split(
    paint_body: Callable[[], None],
    paint_action: Callable[[], None] | None = None,
    *,
    paint_left: Callable[[], None] | None = None,
) -> None:
    """Two cards of one height. The document starts on step 2.

    Story: the left edge never jumps when the step changes.
    Steps: the body scrolls, and the button stays at the bottom.
    Downstream: each step paints only its own right pane.
    """
    # Step 1: the same two columns on every step.
    left, right = pane_columns()
    with left:
        _paint_left(paint_left)
    with right:
        st.markdown('<div class="app-pane-right" hidden></div>', unsafe_allow_html=True)
        # Buttons first, so a rerun inside the body cannot drop the click.
        # CSS draws the scroll region above them.
        if paint_action is not None:
            paint_action()
        with st.container(height=PANE_SCROLL_PX, border=False, key="pane_scroll"):
            paint_body()


def _paint_left(paint_left: Callable[[], None] | None) -> None:
    """The guide or the benefits on the left, or the document viewer."""
    if paint_left is not None:
        paint_left()
        return
    render_pdf_viewer()
