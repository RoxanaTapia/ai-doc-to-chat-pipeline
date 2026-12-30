"""Step 1: the Berlin scene beside a short preview of the tour."""

from __future__ import annotations

import hashlib
import html
from pathlib import Path

import streamlit as st

from shared.page_copy import CLIENT_COPY
from shared.theme import STATIC_URL
from steps.chat.highlight import clear_highlight
from steps.screens.guide import render_guide
from steps.tour.actions import pin_actions
from steps.tour.markers import mark_later_step
from steps.tour.panes import render_split
from steps.tour.state import STORY

_HERO = Path(__file__).resolve().parents[2] / "static" / "tour-hero-bg.jpg"


def _hero_url(path: Path = _HERO) -> str:
    """Hero image URL. A short content hash busts caches when the file exists."""
    url = f"{STATIC_URL}tour-hero-bg.jpg"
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
    render_split(_paint_hero, _pin_story_actions, paint_left=render_guide)


def _pin_story_actions() -> None:
    """Start the tour, pinned under the scene."""
    pin_actions(STORY)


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
