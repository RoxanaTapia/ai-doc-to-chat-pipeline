"""The transcript slice the chat paints, and the page it marks."""

from __future__ import annotations

import streamlit as st

from setup.session_keys import DOC_STATUS, MESSAGES, QUEUED_QUESTION
from tour.chat.highlight import cite_question, clear_highlight, highlight_latest
from tour.chat.input import still_open
from tour.copy.page_lines import answered_questions


def settle_status() -> None:
    """Drop a leftover answering line once no question is queued."""
    if st.session_state.get(DOC_STATUS) != "answering":
        return
    if (st.session_state.get(QUEUED_QUESTION) or "").strip():
        return
    st.session_state[DOC_STATUS] = "ready"


def sync_page(highlight: str, question: str, floor: int) -> None:
    """Mark the cited page before the viewer paints, including on a fragment rerun."""
    if highlight == "clear":
        clear_highlight(close_sheet=True)
        return
    if highlight == "latest":
        highlight_latest(floor)
        return
    _cite_scripted(question)


def _cite_scripted(question: str) -> None:
    """Mark the page for a scripted answer once that question has a reply."""
    if question and question in answered_questions(st.session_state.get(MESSAGES)):
        cite_question(question)
        return
    cite_question("")


def pending(only: str | None, *, floor: int) -> str | None:
    """The queued question this pane is waiting on, if it belongs here."""
    question = (st.session_state.get(QUEUED_QUESTION) or "").strip()
    if not question or not still_open(question, floor):
        return None
    if only and question != only:
        return None
    return question


def pairs(floor: int) -> list[tuple[str, dict]]:
    """Question and answer pairs from this slice of the transcript."""
    question = ""
    turns: list[tuple[str, dict]] = []
    for message in list(st.session_state.get(MESSAGES) or [])[floor:]:
        if message.get("role") == "user":
            question = str(message.get("content") or "")
            continue
        if message.get("role") != "assistant":
            continue
        asked = question or str(message.get("for_question") or "")
        turns.append((asked, message))
        question = ""
    return turns
