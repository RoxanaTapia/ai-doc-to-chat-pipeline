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
        '<p class="app-you-ask__label">Your question</p>'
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
    """Every page was searched. The question is quoted once, case unchanged."""
    shown = " ".join((topic or "").strip().split()) or "that"
    safe = html.escape(shown, quote=True)
    return (
        '<p class="app-search-note">Searched all 3 pages of the document, '
        f"nothing about &quot;{safe}&quot;</p>"
    )


def render_guide() -> None:
    """A still preview of the next three steps. Nothing here is clickable."""
    st.markdown(
        """
<div class="app-pane" hidden></div>
<div class="app-guide">
  <p class="app-guide__brand">
    <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
      <path fill="none" stroke="#14a3a3" stroke-width="1.6"
        d="M7 3.5h6.2L18 8.2V19a1.5 1.5 0 0 1-1.5 1.5h-9A1.5 1.5 0 0 1 6 19V5
          A1.5 1.5 0 0 1 7.5 3.5z"/>
      <path fill="none" stroke="#14a3a3" stroke-width="1.6" d="M13 3.6V8h4.4"/>
    </svg>
    <span>Document Chat Tour</span>
  </p>
  <span class="app-guide__rule" aria-hidden="true"></span>
  <h2 class="app-guide__headline">What you'll do in this tour</h2>
  <p class="app-guide__sub">A short walk through the sample NDA.</p>
  <ol class="app-guide__list">
    <li>
      <span class="app-guide__tile" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="22" height="22">
          <path fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"
            d="M6 7.2A3.2 3.2 0 0 1 9.2 4h5.6A3.2 3.2 0 0 1 18 7.2v5.1
              a3.2 3.2 0 0 1-3.2 3.2H10l-3.4 2.4V15.5A3.2 3.2 0 0 1 6 12.3V7.2z"/>
          <path fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"
            d="M10.1 9a1.8 1.8 0 1 1 2.4 1.7c-.4.2-.7.6-.7 1"/>
          <circle cx="11.8" cy="13.5" r=".7" fill="currentColor"/>
        </svg>
      </span>
      <span class="app-guide__copy">
        <span class="app-guide__title">1. Answers with the page</span>
        <span class="app-guide__pay">Ask about the NDA and get a clear answer
          with the page and section that support it.</span>
      </span>
    </li>
    <li>
      <span class="app-guide__tile" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="22" height="22">
          <path fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"
            d="M12 3.5 18.5 6v5.2c0 3.6-2.6 6.4-6.5 8.3-3.9-1.9-6.5-4.7-6.5-8.3V6L12 3.5z"/>
          <path fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"
            stroke-linejoin="round" d="M8.8 12.1 11 14.2 15.3 9.6"/>
        </svg>
      </span>
      <span class="app-guide__copy">
        <span class="app-guide__title">2. Says when it doesn't know</span>
        <span class="app-guide__pay">If the answer isn't in the document,
          it says so instead of guessing.</span>
      </span>
    </li>
    <li>
      <span class="app-guide__tile" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="22" height="22">
          <circle cx="12" cy="8" r="2.6" fill="none" stroke="currentColor" stroke-width="1.6"/>
          <path fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"
            d="M6.5 18.5c.8-2.6 2.8-3.8 5.5-3.8s4.7 1.2 5.5 3.8"/>
        </svg>
      </span>
      <span class="app-guide__copy">
        <span class="app-guide__title">3. Your turn</span>
        <span class="app-guide__pay">Ask your own questions about the sample NDA.</span>
      </span>
    </li>
  </ol>
</div>
""",
        unsafe_allow_html=True,
    )


def render_benefits() -> None:
    """Four promises. The fade plays once each time the visitor opens this step."""
    play = not st.session_state.get("benefits_played")
    st.session_state["benefits_played"] = True
    motion = " app-benefits--play" if play else ""
    st.markdown(
        f"""
<div class="app-pane" hidden></div>
<div class="app-benefits{motion}">
  <h2 class="app-benefits__headline">What you saw, and the engine behind it</h2>
  <span class="app-benefits__rule" aria-hidden="true"></span>
  <p class="app-benefits__sub">Four things this walkthrough is built on.</p>
  <ul class="app-benefits__list">
    <li>
      <span class="app-guide__tile" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor"
          stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6
            a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0
            C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>
          <path d="m9 12 2 2 4-4"/>
        </svg>
      </span>
      <span class="app-benefits__copy">
        <strong>Private by design</strong>
        <span>Only the passages needed for an answer are sent to the AI model.</span>
      </span>
    </li>
    <li class="app-benefits__sep" aria-hidden="true"></li>
    <li>
      <span class="app-guide__tile" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor"
          stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M14 2v4a2 2 0 0 0 2 2h4"/>
          <path d="M4.268 21a2 2 0 0 0 1.727 1H18a2 2 0 0 0 2-2V7l-5-5H6a2 2 0 0 0-2 2v3"/>
          <path d="m9 18-1.5-1.5"/>
          <circle cx="5" cy="14" r="3"/>
        </svg>
      </span>
      <span class="app-benefits__copy">
        <strong>Answers with the page</strong>
        <span>Every answer points to the page and section, so you can check it.</span>
      </span>
    </li>
    <li class="app-benefits__sep" aria-hidden="true"></li>
    <li>
      <span class="app-guide__tile" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor"
          stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M12 5a3 3 0 1 0-5.997.125 4 4 0 0 0-2.526 5.77
            4 4 0 0 0 .556 6.588A4 4 0 1 0 12 18Z"/>
          <path d="M12 5a3 3 0 1 1 5.997.125 4 4 0 0 1 2.526 5.77
            4 4 0 0 1-.556 6.588A4 4 0 1 1 12 18Z"/>
          <path d="M15 13a4.5 4.5 0 0 1-3-4 4.5 4.5 0 0 1-3 4"/>
          <path d="M17.599 6.5a3 3 0 0 0 .399-1.375"/>
          <path d="M6.003 5.125A3 3 0 0 0 6.401 6.5"/>
          <path d="M3.477 10.896a4 4 0 0 1 .585-.396"/>
          <path d="M19.938 10.5a4 4 0 0 1 .585.396"/>
          <path d="M6 18a4 4 0 0 1-1.967-.516"/>
          <path d="M19.967 17.484A4 4 0 0 1 18 18"/>
        </svg>
      </span>
      <span class="app-benefits__copy">
        <strong>Your choice of model</strong>
        <span>Claude by default. OpenAI or Grok on request.</span>
      </span>
    </li>
    <li class="app-benefits__sep" aria-hidden="true"></li>
    <li>
      <span class="app-guide__tile" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor"
          stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M3 7V5a2 2 0 0 1 2-2h2"/>
          <path d="M17 3h2a2 2 0 0 1 2 2v2"/>
          <path d="M21 17v2a2 2 0 0 1-2 2h-2"/>
          <path d="M7 21H5a2 2 0 0 1-2-2v-2"/>
          <circle cx="12" cy="12" r="3"/>
          <path d="m16 16-1.9-1.9"/>
        </svg>
      </span>
      <span class="app-benefits__copy">
        <strong>Own search engine</strong>
        <span>Keyword and meaning search combined, built for your documents.</span>
      </span>
    </li>
  </ul>
  <p class="app-benefits__foot">
    <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor"
      stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6
        a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0
        C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>
      <path d="m9 12 2 2 4-4"/>
    </svg>
    <span>
      <strong>Built with care. Designed for trust.</strong>
      <span>Your documents, your rules.</span>
    </span>
  </p>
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
