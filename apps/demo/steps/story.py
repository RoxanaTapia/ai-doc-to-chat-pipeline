"""Step 1: the Berlin scene beside a short preview of the tour."""

from __future__ import annotations

import base64
import html
from pathlib import Path

import streamlit as st

from shared.page_copy import CLIENT_COPY

from .actions import pin_actions
from .panes import clear_highlight, render_split
from .state import STORY

_HERO = Path(__file__).resolve().parents[1] / "assets" / "tour-hero-bg.jpg"


def render_story_step() -> None:
    """The scene and three steps. The document opens on the next step.

    Story: a partner needs an answer before Friday.
    Steps: the rows sit in the left pane, the note sits in the right.
    Downstream: Start the tour opens the one ready-made question.
    """
    clear_highlight(close_sheet=True)
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)
    _paint_hero_image()

    def _body() -> None:
        st.markdown('<div class="app-story" hidden></div>', unsafe_allow_html=True)
        title = html.escape(CLIENT_COPY["hero_title"])
        title = title.replace("(an NDA)", "<em>(an NDA)</em>")
        art = _hero_src()
        image = f'<img class="app-hero__art" alt="" src="{art}">' if art else ""
        st.markdown(
            f"{image}"
            '<div class="app-hero">'
            f'<p class="app-hero__kicker">{html.escape(CLIENT_COPY["hero_kicker"])}</p>'
            f'<h2 class="app-hero__title">{title}</h2>'
            '<span class="app-hero__rule" aria-hidden="true"></span>'
            f'<p class="app-hero__lead">{html.escape(CLIENT_COPY["hero_lead"])}</p>'
            "</div>",
            unsafe_allow_html=True,
        )

    render_split(_body, lambda: pin_actions(STORY), preview=True)


def _hero_src() -> str:
    """A data URL for the committed illustration, or empty when the file is missing."""
    if not _HERO.is_file():
        return ""
    encoded = base64.b64encode(_HERO.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _paint_hero_image() -> None:
    """Keep a CSS hook so the panel background stays a flat field behind the image."""
    if not _hero_src():
        return
    st.markdown('<div class="app-hero-ready" hidden></div>', unsafe_allow_html=True)
