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
    Steps: the rows sit in the left pane, the note sits in the right.
    Downstream: Start the tour opens the one ready-made question.
    """
    clear_highlight(close_sheet=True)
    mark_later_step()

    def _body() -> None:
        _paint_hero()

    render_split(_body, lambda: pin_actions(STORY), paint_left=render_guide)


def _paint_hero() -> None:
    """The kicker, the title, the lead, and the scene when the image is on disk."""
    title = html.escape(CLIENT_COPY["hero_title"])
    title = title.replace("(an NDA)", "<em>(an NDA)</em>")
    art = ""
    if _HERO.is_file():
        art = (
            '<div class="app-hero__frame">'
            f'<img class="app-hero__art" alt="" src="{_HERO_URL}">'
            "</div>"
        )
    st.markdown(
        '<div class="app-story app-hero-stack">'
        '<div class="app-hero">'
        f'<p class="app-hero__kicker">{html.escape(CLIENT_COPY["hero_kicker"])}</p>'
        f'<h2 class="app-hero__title">{title}</h2>'
        '<span class="app-hero__rule" aria-hidden="true"></span>'
        f'<p class="app-hero__lead">{html.escape(CLIENT_COPY["hero_lead"])}</p>'
        "</div>"
        f"{art}"
        "</div>",
        unsafe_allow_html=True,
    )
