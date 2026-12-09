"""The two panes shared by every step. The document is always on the left."""

from __future__ import annotations

import html
from collections.abc import Callable

import streamlit as st

from document.viewer import render_pdf_viewer
from setup.session_keys import MESSAGES, OPEN_PAGE_PREVIEW

PANE_SCROLL_PX = 420


def render_split(
    paint_body: Callable[[], None],
    paint_action: Callable[[], None] | None = None,
    *,
    preview: bool = False,
    note: str | None = None,
) -> None:
    """Two cards of one height. The document starts on step 2.

    Story: the left edge never jumps when the step changes.
    Steps: the body scrolls, and the button stays at the bottom.
    Downstream: each step paints only its own right pane.
    """
    # Step 1: the same two columns on every step.
    left, right = st.columns([5, 6], gap="medium")
    with left:
        if preview:
            render_guide()
        else:
            render_pdf_viewer(note=note)
    with right:
        st.markdown('<div class="app-pane-right" hidden></div>', unsafe_allow_html=True)
        # Buttons first, so a rerun inside the body cannot drop the click.
        # CSS draws the scroll region above them.
        if paint_action is not None:
            paint_action()
        with st.container(height=PANE_SCROLL_PX, border=False, key="pane_scroll"):
            paint_body()


def you_ask(question: str) -> str:
    """A chat bubble for a scripted question, with a short label."""
    safe = html.escape(question)
    return (
        '<div class="app-you-ask">'
        '<p class="app-you-ask__label">You ask</p>'
        f'<p class="app-you-ask__q">{safe}</p>'
        "</div>"
    )


def cite_question(question: str) -> None:
    """Mark the page that answers this question, so the pane can scroll to it."""
    found = None
    pending = ""
    for message in st.session_state.get(MESSAGES) or []:
        if message.get("role") == "user":
            pending = str(message.get("content") or "")
            continue
        if message.get("role") == "assistant" and pending == question:
            found = message
    if not found or not list(found.get("sources") or []):
        clear_highlight(close_sheet=True)
        return
    source = list(found.get("sources") or [])[0]
    st.session_state["highlight_cleared"] = False
    st.session_state["cited_page_number"] = source.get("page")
    quote = source.get("quote") or source.get("preview") or ""
    st.session_state["cited_page_quote"] = quote
    st.session_state[OPEN_PAGE_PREVIEW] = None


def search_note(topic: str) -> str:
    """The step 4 bar: every page was searched and the topic was not there."""
    clean = " ".join(topic.strip().rstrip("?").split()) or "that"
    safe = clean.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return (
        f'<p class="app-search-note">Searched all 3 pages of the document, '
        f"nothing about {safe}</p>"
    )


def render_guide() -> None:
    """Three still rows: ask, answer, then the page."""
    st.markdown(
        """
<div class="app-pane" hidden></div>
<div class="app-pane__head"><p class="app-doc-flat__title">What you get</p></div>
<ul class="app-guide">
  <li>
    <span class="app-guide__icon" aria-hidden="true">
      <svg viewBox="0 0 24 24" width="22" height="22">
        <circle cx="11" cy="11" r="6" fill="none" stroke="currentColor" stroke-width="1.8"/>
        <path d="M16 16l4 4" fill="none" stroke="currentColor"
          stroke-width="1.8" stroke-linecap="round"/>
      </svg>
    </span>
    <span>Ask a question</span>
  </li>
  <li>
    <span class="app-guide__icon" aria-hidden="true">
      <svg viewBox="0 0 24 24" width="22" height="22">
        <path d="M6 7h12M6 12h8M6 17h5" fill="none" stroke="currentColor"
          stroke-width="1.8" stroke-linecap="round"/>
      </svg>
    </span>
    <span>Get a short answer</span>
  </li>
  <li>
    <span class="app-guide__icon" aria-hidden="true">
      <svg viewBox="0 0 24 24" width="22" height="22">
        <rect x="6" y="4" width="12" height="16" rx="1.6" fill="none"
          stroke="currentColor" stroke-width="1.8"/>
        <path d="M9 9h6M9 13h6" fill="none" stroke="currentColor"
          stroke-width="1.8" stroke-linecap="round"/>
      </svg>
    </span>
    <span>See the exact page</span>
  </li>
</ul>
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
