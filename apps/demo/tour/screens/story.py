"""Step 1: the Berlin scene beside a short preview of the tour."""

from __future__ import annotations

import hashlib
import html
from pathlib import Path

import streamlit as st

from tour.chat.highlight import clear_highlight
from tour.copy.sentences import CLIENT_COPY
from tour.page.actions import pin_actions
from tour.page.markers import mark_later_step
from tour.page.panes import render_split
from tour.page.state import STORY
from tour.style import STATIC_URL

_HERO = Path(__file__).resolve().parents[2] / "static" / "hero.jpg"


def _hero_url(path: Path = _HERO) -> str:
    """Hero image URL. A short content hash busts caches when the file exists."""
    url = f"{STATIC_URL}hero.jpg"
    if not path.is_file():
        return url
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:10]
    return f"{url}?v={digest}"


_HERO_URL = _hero_url()


def render_story_step() -> None:
    """The scene and three steps. The document opens on the next step.

    Story: a partner needs an answer before Friday.
    Steps: clear the page mark, mark the later step, then paint the two panes.
    Downstream: Start the tour opens the one ready-made question.
    """
    # Step 1: page 1, with nothing marked.
    clear_highlight(close_sheet=True)
    # Step 2: the later-step mark.
    mark_later_step()
    # Step 3: the guide on the left, the scene on the right.
    render_split(_paint_hero, lambda: pin_actions(STORY), paint_left=render_guide)


def _paint_hero() -> None:
    """The kicker, the title, the lead, and the scene when the image is on disk."""
    title = html.escape(CLIENT_COPY["hero_title"])
    title = title.replace("(an NDA)", "<em>(an NDA)</em>")
    st.markdown(_hero_html(title), unsafe_allow_html=True)


def _hero_html(title: str) -> str:
    """The story card. The image is left out when the file is missing."""
    art = ""
    if _HERO.is_file():
        art = (
            '<div class="app-hero__frame">'
            f'<img class="app-hero__art" alt="" src="{_HERO_URL}">'
            "</div>"
        )
    return (
        '<div class="app-story app-hero-stack">'
        '<div class="app-hero">'
        f'<p class="app-hero__kicker">{html.escape(CLIENT_COPY["hero_kicker"])}</p>'
        f'<h2 class="app-hero__title">{title}</h2>'
        '<span class="app-hero__rule" aria-hidden="true"></span>'
        f'<p class="app-hero__lead">{html.escape(CLIENT_COPY["hero_lead"])}</p>'
        "</div>"
        f"{art}"
        "</div>"
    )


def render_guide() -> None:
    """The left pane on the story. The three rows match the tour that follows.

    Story: the visitor reads what the next three steps will show.
    Steps: paint the still preview. Nothing here is clickable.
    Downstream: Start the tour opens Ask.
    """
    # Step 1: the still preview.
    st.markdown(_GUIDE_HTML, unsafe_allow_html=True)


_GUIDE_HTML = """
<div class="app-pane" hidden></div>
<div class="app-guide">
  <p class="app-guide__brand">
    <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
      <path fill="none" stroke="currentColor" stroke-width="1.6"
        d="M7 3.5h6.2L18 8.2V19a1.5 1.5 0 0 1-1.5 1.5h-9A1.5 1.5 0 0 1 6 19V5
          A1.5 1.5 0 0 1 7.5 3.5z"/>
      <path fill="none" stroke="currentColor" stroke-width="1.6" d="M13 3.6V8h4.4"/>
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
"""
