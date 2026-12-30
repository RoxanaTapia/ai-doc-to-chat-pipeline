"""The chat body: the tip, the empty line, the bubbles, and the suggestions."""

from __future__ import annotations

import html

import streamlit as st

from setup.session import CHAT_TIP_CLOSED, DOC_STATUS, MESSAGES, QUEUED_QUESTION
from tour.chat.bubble import answer_bubble, bubble
from tour.chat.highlight import Highlight, cite_question, clear_highlight, highlight_latest
from tour.chat.input import still_open
from tour.copy.pick_sentence import answered_questions
from tour.copy.sentences import YOUR_TURN_CHIPS

_WAIT = "Reading the document"


def bulb() -> str:
    """A small outline lightbulb in the accent color."""
    return (
        '<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true">'
        '<path fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" '
        'd="M9.2 18h5.6M10.2 21h3.6"/>'
        '<path fill="none" stroke="currentColor" stroke-width="1.6" '
        'd="M12 3.2a5.6 5.6 0 0 0-3 10.2c.5.4.8 1 .8 1.6v1.2h4.4'
        'v-1.2c0-.6.3-1.2.8-1.6A5.6 5.6 0 0 0 12 3.2z"/>'
        "</svg>"
    )


def paint_tip(tip: str) -> None:
    """A bar under the header. Closing it only sets a session flag."""
    if st.session_state.get(CHAT_TIP_CLOSED):
        return
    with st.container(key="chat_tip"):
        st.markdown(
            f'<div class="app-tipbar">{bulb()}<p>{html.escape(tip)}</p></div>',
            unsafe_allow_html=True,
        )
        st.button("×", key="chat_tip_close", on_click=_close_tip)


def paint_empty(line: str, *, near_input: bool = False) -> None:
    """Centered prompt. Your turn sits the line just above the field."""
    klass = "app-chat-empty app-chat-empty--ask" if near_input else "app-chat-empty"
    mark = "" if near_input else '<span class="app-chat-empty__icon" aria-hidden="true">?</span>'
    with st.container(border=False, key="tour_chat"):
        st.markdown(
            '<div class="app-chat" data-chat-count="0" data-chat-phase="done" hidden></div>'
            f'<div class="{klass}">{mark}<p>{html.escape(line)}</p></div>',
            unsafe_allow_html=True,
        )


def paint_transcript(turns: list[tuple[str, dict]], pending: str | None) -> None:
    """User bubbles on the right, answer bubbles on the left, oldest first."""
    count = len(turns) + (1 if pending else 0)
    phase = "wait" if pending else "done"
    with st.container(border=False, key="tour_chat"):
        st.markdown(
            (
                f'<div class="app-chat" data-chat-count="{count}" '
                f'data-chat-phase="{phase}" hidden></div>'
            ),
            unsafe_allow_html=True,
        )
        for question, message in turns:
            st.markdown(bubble(question), unsafe_allow_html=True)
            st.markdown(answer_bubble(question, message), unsafe_allow_html=True)
        if pending:
            st.markdown(bubble(pending), unsafe_allow_html=True)
            st.markdown(
                '<div class="app-typing" role="status">'
                '<span class="app-typing__dots" aria-hidden="true">'
                "<span></span><span></span><span></span></span>"
                f'<span class="app-typing__label">{html.escape(_WAIT)}</span>'
                "</div>",
                unsafe_allow_html=True,
            )


def paint_suggestions() -> None:
    """A hover list. The questions are not buttons."""
    lines = "".join(f"<p>{html.escape(step['label'])}</p>" for step in YOUR_TURN_CHIPS)
    st.markdown(
        '<div class="app-suggest">'
        f'<button type="button" class="app-suggest__toggle">{bulb()}Suggested questions</button>'
        f'<div class="app-suggest__pop" role="note">{lines}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def _close_tip() -> None:
    """Hide the tip for this visit. This is not a question."""
    st.session_state[CHAT_TIP_CLOSED] = True


def settle_status() -> None:
    """Drop a leftover answering line once no question is queued."""
    if st.session_state.get(DOC_STATUS) != "answering":
        return
    if (st.session_state.get(QUEUED_QUESTION) or "").strip():
        return
    st.session_state[DOC_STATUS] = "ready"


def sync_page(highlight: Highlight, question: str, since: int) -> None:
    """Mark the cited page before the viewer paints, including on a fragment rerun."""
    if highlight is Highlight.CLEAR:
        clear_highlight(close_sheet=True)
        return
    if highlight is Highlight.LATEST:
        highlight_latest(since)
        return
    _cite_scripted(question)


def _cite_scripted(question: str) -> None:
    """Mark the page for a scripted answer once that question has a reply."""
    if question and question in answered_questions(st.session_state.get(MESSAGES)):
        cite_question(question)
        return
    cite_question("")


def pending(only_question: str | None, *, since: int) -> str | None:
    """The queued question this pane is waiting on, if it belongs here."""
    question = (st.session_state.get(QUEUED_QUESTION) or "").strip()
    if not question or not still_open(question, since):
        return None
    if only_question and question != only_question:
        return None
    return question


def pairs(since: int) -> list[tuple[str, dict]]:
    """Question and answer pairs from this slice of the transcript."""
    question = ""
    turns: list[tuple[str, dict]] = []
    for message in list(st.session_state.get(MESSAGES) or [])[since:]:
        if message.get("role") == "user":
            question = str(message.get("content") or "")
            continue
        if message.get("role") != "assistant":
            continue
        asked = question or str(message.get("for_question") or "")
        turns.append((asked, message))
        question = ""
    return turns
