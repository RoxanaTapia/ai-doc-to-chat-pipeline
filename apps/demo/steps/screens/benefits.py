"""Four promises on the close. The fade plays once each time this step opens."""

from __future__ import annotations

import streamlit as st

from setup.session_keys import BENEFITS_PLAYED


def render_benefits() -> None:
    """The left pane on Done. The fade plays once each time the visitor opens this step.

    Story: four promises sit beside the close card.
    Steps: remember that the fade has played, then paint the list.
    Downstream: the close card reads the same flag before this pane sets it.
    """
    # Step 1: the fade plays once each time this step opens.
    motion = _benefits_motion()
    # Step 2: the four promises.
    st.markdown(_benefits_html(motion), unsafe_allow_html=True)


def _benefits_motion() -> str:
    """The play class on the first open. Later opens stay still."""
    play = not st.session_state.get(BENEFITS_PLAYED)
    st.session_state[BENEFITS_PLAYED] = True
    return " app-benefits--play" if play else ""


def _benefits_html(motion: str) -> str:
    """The four promises. The HTML stays exact."""
    return f"""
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
"""
