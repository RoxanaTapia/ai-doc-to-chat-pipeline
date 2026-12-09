"""The two panes shared by every step. The document is always on the left."""

from __future__ import annotations

import html
from collections.abc import Callable

import streamlit as st

from document.viewer import render_pdf_viewer
from setup.session_keys import MESSAGES, OPEN_PAGE_PREVIEW
from shared.page_copy import STARTER_CHIPS

PANE_SCROLL_PX = 420


def render_split(
    paint_body: Callable[[], None],
    paint_action: Callable[[], None] | None = None,
    *,
    preview: bool = False,
    benefits: bool = False,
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
        if benefits:
            render_benefits()
        elif preview:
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
    """A still preview of the next three steps. Nothing here is clickable."""
    question = html.escape(STARTER_CHIPS[0]["question"])
    st.markdown(
        f"""
<div class="app-pane" hidden></div>
<div class="app-guide">
  <div class="app-guide__top">
    <p class="app-guide__heading">What you'll do in this tour</p>
    <ol class="app-guide__list">
      <li>
        <span class="app-guide__tile" aria-hidden="true">
          <svg viewBox="0 0 24 24" width="20" height="20">
            <circle cx="11" cy="11" r="6" fill="none" stroke="currentColor" stroke-width="1.8"/>
            <path d="M16 16l4 4" fill="none" stroke="currentColor"
              stroke-width="1.8" stroke-linecap="round"/>
          </svg>
        </span>
        <span class="app-guide__copy">
          <span class="app-guide__title">1 · Ask a question</span>
          <span class="app-guide__pay">Get the answer, with the page that proves it.</span>
        </span>
      </li>
      <li>
        <span class="app-guide__tile" aria-hidden="true">
          <svg viewBox="0 0 24 24" width="20" height="20">
            <rect x="6" y="4" width="12" height="16" rx="1.6" fill="none"
              stroke="currentColor" stroke-width="1.8"/>
            <path d="M9 12h6" fill="none" stroke="currentColor"
              stroke-width="1.8" stroke-linecap="round"/>
          </svg>
        </span>
        <span class="app-guide__copy">
          <span class="app-guide__title">2 · Not in the document</span>
          <span class="app-guide__pay">See it say so instead of guessing.</span>
        </span>
      </li>
      <li>
        <span class="app-guide__tile" aria-hidden="true">
          <svg viewBox="0 0 24 24" width="20" height="20">
            <circle cx="12" cy="8" r="3" fill="none" stroke="currentColor" stroke-width="1.8"/>
            <path d="M6 19c1.2-2.4 3.2-3.6 6-3.6S16.8 16.6 18 19" fill="none"
              stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
          </svg>
        </span>
        <span class="app-guide__copy">
          <span class="app-guide__title">3 · Your turn</span>
          <span class="app-guide__pay">Ask anything about the sample NDA.</span>
        </span>
      </li>
    </ol>
  </div>
  <div class="app-guide__preview" aria-hidden="true">
    <div class="app-you-ask app-you-ask--mini">
      <p class="app-you-ask__label">You ask</p>
      <p class="app-you-ask__q">{question}</p>
    </div>
    <div class="app-mini-card">
      <p>3 years. The agreement runs for three years from the day you sign.</p>
      <span class="app-mini-badge">Page 2</span>
    </div>
  </div>
  <p class="app-guide__foot">About 2 minutes · No sign-up</p>
</div>
""",
        unsafe_allow_html=True,
    )


def render_benefits() -> None:
    """What the close step shows instead of the document. Nothing here is clickable."""
    st.markdown(
        """
<div class="app-pane" hidden></div>
<div class="app-benefits">
  <p class="app-guide__heading">What you get</p>
  <ul class="app-benefits__list">
    <li>
      <span class="app-guide__tile" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="18" height="18">
          <rect x="6" y="10" width="12" height="9" rx="1.6" fill="none"
            stroke="currentColor" stroke-width="1.7"/>
          <path d="M8.5 10V8a3.5 3.5 0 0 1 7 0v2" fill="none"
            stroke="currentColor" stroke-width="1.7"/>
        </svg>
      </span>
      <span><strong>Private by design.</strong>
        Only the passages needed go to the AI, never the whole file.</span>
    </li>
    <li>
      <span class="app-guide__tile" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="18" height="18">
          <rect x="5" y="7" width="14" height="10" rx="2" fill="none"
            stroke="currentColor" stroke-width="1.7"/>
          <path d="M9 7V5h6v2" fill="none" stroke="currentColor" stroke-width="1.7"/>
        </svg>
      </span>
      <span><strong>Your choice of model.</strong>
        Claude by default, OpenAI or Grok on request.</span>
    </li>
    <li>
      <span class="app-guide__tile" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="18" height="18">
          <rect x="6" y="4" width="12" height="16" rx="1.6" fill="none"
            stroke="currentColor" stroke-width="1.7"/>
          <path d="M9 9h6M9 13h4" fill="none" stroke="currentColor"
            stroke-width="1.7" stroke-linecap="round"/>
        </svg>
      </span>
      <span><strong>Every answer cites its page,</strong> so you can check it.</span>
    </li>
    <li>
      <span class="app-guide__tile" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="18" height="18">
          <circle cx="12" cy="12" r="7" fill="none" stroke="currentColor" stroke-width="1.7"/>
          <path d="M8 8l8 8" fill="none" stroke="currentColor"
            stroke-width="1.7" stroke-linecap="round"/>
        </svg>
      </span>
      <span><strong>Says clearly</strong> when something is not in the document.</span>
    </li>
    <li>
      <span class="app-guide__tile" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="18" height="18">
          <circle cx="11" cy="11" r="6" fill="none" stroke="currentColor" stroke-width="1.7"/>
          <path d="M16 16l4 4" fill="none" stroke="currentColor"
            stroke-width="1.7" stroke-linecap="round"/>
        </svg>
      </span>
      <span><strong>Hybrid search.</strong>
        Matches keywords and meaning (BM25 + vector search).</span>
    </li>
    <li>
      <span class="app-guide__tile" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="18" height="18">
          <path d="M8 8l-3 4 3 4M16 8l3 4-3 4M13 6l-2 12" fill="none"
            stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/>
        </svg>
      </span>
      <span><strong>Built in Python,</strong> runs on my server or yours.</span>
    </li>
  </ul>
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
