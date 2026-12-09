"""The two panes shared by every step. The document is always on the left."""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from document.viewer import render_pdf_viewer
from setup.session_keys import OPEN_PAGE_PREVIEW


def render_split(
    paint_right: Callable[[], None],
    *,
    preview: bool = False,
    note: str | None = None,
) -> None:
    """Two cards of one height. The document starts on step 2.

    Story: the left edge never jumps when the step changes.
    Steps: the same header height, then the step, with the button at the bottom.
    Downstream: each step paints only its own right pane.
    """
    # Step 1: the same two columns on every step.
    left, right = st.columns([5, 6], gap="small")
    with left:
        if preview:
            render_reel()
        else:
            render_pdf_viewer(note=note)
    with right:
        st.markdown('<div class="app-pane-right" hidden></div>', unsafe_allow_html=True)
        paint_right()


def render_reel() -> None:
    """A short loop: a question, the answer, then the highlighted page."""
    st.markdown(
        """
<div class="app-pane" hidden></div>
<div class="app-pane__head"><p class="app-doc-flat__title">How an answer looks</p></div>
<div class="app-reel" aria-hidden="true">
  <div class="app-reel__frame">
    <p class="app-reel__kicker">Question</p>
    <p class="app-reel__q">How long does this last?</p>
    <p class="app-reel__fine">Ask in plain words.
    The answer comes back with the page that proves it.</p>
  </div>
  <div class="app-reel__frame">
    <p class="app-reel__kicker">Answer</p>
    <p class="app-reel__a">Three years.</p>
    <p class="app-reel__fine">The agreement stays in effect
    for three years from the date of signing.</p>
    <p class="app-reel__badge">Page 2 · Section 4</p>
  </div>
  <div class="app-reel__frame">
    <p class="app-reel__kicker">Page</p>
    <div class="app-reel__page">
      <span></span><span></span><span></span>
      <span class="is-hit"></span>
      <span></span><span></span><span></span>
    </div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


def clear_highlight(*, close_sheet: bool = False) -> None:
    """Page 1, with nothing marked, until a page badge is opened."""
    st.session_state["highlight_cleared"] = True
    st.session_state["cited_page_number"] = None
    st.session_state["cited_page_quote"] = ""
    if close_sheet:
        st.session_state[OPEN_PAGE_PREVIEW] = None
