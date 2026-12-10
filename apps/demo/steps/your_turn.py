"""Step 4: a chat of this session's questions. Finish opens the close."""

from __future__ import annotations

import streamlit as st

from setup.session_keys import MESSAGES, OPEN_PAGE_PREVIEW, YOUR_TURN_FLOOR
from setup.settings import DemoSettings

from .chat import render_open_chat
from .state import YOURS


def render_your_turn(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """A chat. Only Send, Enter, and a suggestion ask a question.

    Story: earlier tour answers stay out of this pane.
    Steps: the transcript, the pinned input, then the suggestions.
    Downstream: Finish tour opens the closing card.
    """
    _remember_floor()
    _highlight_latest()
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)
    render_open_chat(settings=settings, show_sidebar=show_sidebar, step=YOURS)


def _remember_floor() -> None:
    """The first visit marks where the tour answers end."""
    if YOUR_TURN_FLOOR not in st.session_state:
        st.session_state[YOUR_TURN_FLOOR] = len(st.session_state.get(MESSAGES) or [])


def _highlight_latest() -> None:
    """Highlight the latest Your turn answer. A refusal clears the mark."""
    floor = int(st.session_state.get(YOUR_TURN_FLOOR) or 0)
    question = ""
    latest: dict | None = None
    for message in list(st.session_state.get(MESSAGES) or [])[floor:]:
        if message.get("role") == "user":
            question = str(message.get("content") or "")
            continue
        if message.get("role") != "assistant":
            continue
        latest = message
        del question
    if latest is None:
        _clear_highlight()
        return
    sources = list(latest.get("sources") or [])
    if not sources:
        _clear_highlight()
        return
    source = sources[0]
    st.session_state["highlight_cleared"] = False
    st.session_state["cited_page_number"] = source.get("page")
    quote = source.get("quote") or source.get("preview") or ""
    st.session_state["cited_page_quote"] = quote
    st.session_state["cited_page_answer"] = str(latest.get("content") or "")
    st.session_state[OPEN_PAGE_PREVIEW] = None


def _clear_highlight() -> None:
    st.session_state["highlight_cleared"] = True
    st.session_state["cited_page_number"] = None
    st.session_state["cited_page_quote"] = ""
    st.session_state["cited_page_answer"] = ""
    st.session_state[OPEN_PAGE_PREVIEW] = None
