"""The cited page. Chat, the scripted steps, and the viewer all use this.

Story: an answer names a page, and that page is the one the visitor should see.
Steps: clear the mark, or store the cited page, quote, and answer.
Downstream: the viewer reads those session keys and paints the passage.
"""

from __future__ import annotations

from enum import Enum

import streamlit as st

from setup.session import (
    CITED_PAGE_ANSWER,
    CITED_PAGE_NUMBER,
    CITED_PAGE_QUOTE,
    HIGHLIGHT_CLEARED,
    MESSAGES,
    OPEN_PAGE_PREVIEW,
)


class Highlight(Enum):
    """Which page mark a chat pane wants before the viewer paints."""

    CITE = "cite"
    LATEST = "latest"
    CLEAR = "clear"


def clear_highlight(*, close_sheet: bool = False) -> None:
    """Page 1, with nothing marked, until a page badge is opened."""
    st.session_state[HIGHLIGHT_CLEARED] = True
    st.session_state[CITED_PAGE_NUMBER] = None
    st.session_state[CITED_PAGE_QUOTE] = ""
    if close_sheet:
        st.session_state[OPEN_PAGE_PREVIEW] = None


def mark_source(source: dict, *, answer: str | None = None) -> None:
    """Highlight one passage. The answer is stored only when the caller has it."""
    st.session_state[HIGHLIGHT_CLEARED] = False
    st.session_state[CITED_PAGE_NUMBER] = source.get("page")
    quote = source.get("quote") or source.get("preview") or ""
    st.session_state[CITED_PAGE_QUOTE] = quote
    if answer is not None:
        st.session_state[CITED_PAGE_ANSWER] = answer
    st.session_state[OPEN_PAGE_PREVIEW] = None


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
    mark_source(list(found.get("sources") or [])[0])


def highlight_latest(since: int) -> None:
    """Highlight the latest open-chat answer. A refusal clears the mark."""
    latest: dict | None = None
    for message in list(st.session_state.get(MESSAGES) or [])[since:]:
        if message.get("role") == "user":
            continue
        if message.get("role") != "assistant":
            continue
        latest = message
    if latest is None or not list(latest.get("sources") or []):
        clear_highlight(close_sheet=True)
        return
    mark_source(list(latest.get("sources") or [])[0], answer=str(latest.get("content") or ""))
