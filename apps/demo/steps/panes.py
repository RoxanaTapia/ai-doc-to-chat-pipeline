"""The two panes shared by every step. The document is always on the left."""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from document.viewer import render_pdf_viewer
from setup.session_keys import OPEN_PAGE_PREVIEW


def render_split(
    paint_right: Callable[[], None],
    *,
    caption: str | None = None,
    note: str | None = None,
) -> None:
    """Document on the left, this step on the right. Phone stacks them.

    Story: the left edge never jumps when the step changes.
    Steps: the viewer, then the step content, with the button at the bottom.
    Downstream: each step paints only its own right pane.
    """
    # Step 1: the same two columns on every step.
    left, right = st.columns([5, 6], gap="large")
    with left:
        render_pdf_viewer(caption=caption, note=note)
    with right:
        paint_right()


def clear_highlight(*, close_sheet: bool = False) -> None:
    """Page 1, with nothing marked, until a page badge is opened."""
    st.session_state["highlight_cleared"] = True
    st.session_state["cited_page_number"] = None
    st.session_state["cited_page_quote"] = ""
    if close_sheet:
        st.session_state[OPEN_PAGE_PREVIEW] = None
