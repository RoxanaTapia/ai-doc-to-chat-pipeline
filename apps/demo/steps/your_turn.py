"""Step 4: a chat of this session's questions. Finish opens the close."""

from __future__ import annotations

import threading
import time

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from answer.attempt import start_or_resume_attempt
from answer.busy_screen import TypingLine
from answer.cite import append_chat_message, render_answer_card, save_answer_and_repaint
from answer.look_up import look_up
from document.page import render_document
from document.viewer import render_pdf_viewer
from question.form import finish_ask
from question.queue import queue_question, user_turn_open
from setup.session_keys import (
    DEVELOPER_MODE,
    DOC_STATUS,
    INDEXED_DOC_STATS,
    MESSAGES,
    OPEN_PAGE_PREVIEW,
    QUEUED_QUESTION,
    UPLOADED_PDF_BYTES,
    YOUR_TURN_FLOOR,
)
from setup.settings import DemoSettings
from shared.models import PageSlots
from shared.page_copy import YOUR_TURN_CHIPS

from .actions import pin_actions
from .panes import you_ask
from .state import YOURS

_CHAT_HEIGHT = 280


def render_your_turn(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """A chat. Only Enter and a suggestion send a question.

    Story: earlier tour answers stay out of this pane.
    Steps: the transcript, the pinned input, then a queued look-up.
    Downstream: Finish tour opens the closing card.
    """
    _remember_floor()
    _settle_status()
    _highlight_latest()
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)
    left, right = st.columns([5, 6], gap="medium")
    with left:
        render_pdf_viewer()
    with right:
        st.markdown(
            '<div class="app-pane-right" hidden></div>'
            '<div class="app-your-turn" hidden></div>',
            unsafe_allow_html=True,
        )
        pin_actions(YOURS)
        st.title("Your turn")
        pending = _pending_question()
        turns = _your_turns()
        _paint_chat(turns, pending)
        prompt = st.chat_input("Ask about this document", key="your_chat_input")
        st.markdown(
            '<p class="app-chat-model">Claude · only the relevant passages go to the AI</p>',
            unsafe_allow_html=True,
        )
        if isinstance(prompt, str) and prompt.strip():
            queue_question(st.session_state, prompt)
            st.rerun()
    _run_if_queued(settings=settings, show_sidebar=show_sidebar)


def _paint_chat(turns: list[tuple[str, dict]], pending: str | None) -> None:
    """Bubbles and cards, oldest first. Suggestions only while the chat is empty."""
    count = len(turns) + (1 if pending else 0)
    with st.container(height=_CHAT_HEIGHT, border=False, key="your_chat"):
        st.markdown(
            f'<div class="app-chat" data-chat-count="{count}" hidden></div>',
            unsafe_allow_html=True,
        )
        if not turns and not pending:
            _paint_suggestions()
        for question, message in turns:
            st.markdown(you_ask(question), unsafe_allow_html=True)
            _paint_answer(question, message)
        if pending:
            st.markdown(you_ask(pending), unsafe_allow_html=True)
            st.markdown(
                '<div class="app-chat-wait" role="status">Looking through the document…</div>',
                unsafe_allow_html=True,
            )


def _paint_suggestions() -> None:
    """One button under the next, inside the chat. A click sends that question."""
    st.markdown(
        '<p class="app-chip-caption">Try one of these</p>',
        unsafe_allow_html=True,
    )
    for step in YOUR_TURN_CHIPS:
        st.button(
            step["label"],
            key=f"chip_{step['label']}",
            on_click=queue_question,
            args=(st.session_state, step["question"]),
        )


def _paint_answer(question: str, message: dict) -> None:
    """The stored card. A page badge scrolls the PDF and does not rerun the chat."""
    stats = st.session_state.get(INDEXED_DOC_STATS) or {}
    render_answer_card(
        question=question,
        answer=str(message.get("content") or ""),
        sources=list(message.get("sources") or []),
        refusal=message.get("refusal"),
        expanded=True,
        timing=message.get("timing"),
        developer_mode=bool(st.session_state.get(DEVELOPER_MODE)),
        page_count=int(stats.get("text_pages") or stats.get("pages") or 0),
        any_blank_pages=int(stats.get("blank_pages") or 0) > 0,
        pdf_bytes=st.session_state.get(UPLOADED_PDF_BYTES),
        card_key=str(message.get("paint_id") or question),
        show_question=False,
        page_jump=True,
    )


def _run_if_queued(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """Look up the queued question. The chat already shows the waiting line."""
    question = (st.session_state.get(QUEUED_QUESTION) or "").strip()
    if not question or not _open_on_this_step(question):
        if question:
            finish_ask(question)
        return
    with st.container(key="tour_prep"):
        doc = render_document(settings=settings, show_sidebar=show_sidebar)
        if not doc.chat_ready:
            return
        if not user_turn_open(st.session_state[MESSAGES], question):
            append_chat_message("user", question)
        attempt = start_or_resume_attempt(question)
        started = time.perf_counter()
        looked_up = look_up(attempt, settings=settings, total_start=started)
        typing = TypingLine(
            timer_placeholder=st.empty(),
            typing_slot=st.empty(),
            stop_timer=threading.Event(),
            script_ctx=get_script_run_ctx(),
            started=started,
        )
        slots = PageSlots(status=doc.status_slot, chips=st.empty(), answers=st.empty())
        save_answer_and_repaint(
            looked_up,
            question=question,
            total_ms=typing.elapsed_ms(),
            typing=typing,
            slots=slots,
            settings=settings,
        )


def _pending_question() -> str | None:
    """The question on screen as waiting, until this step has stored its reply."""
    question = (st.session_state.get(QUEUED_QUESTION) or "").strip()
    if not question or not _open_on_this_step(question):
        return None
    return question


def _open_on_this_step(question: str) -> bool:
    """True until Your turn itself has stored a reply for this ask.

    An earlier step can use the same words. That reply does not close this one.
    """
    floor = int(st.session_state.get(YOUR_TURN_FLOOR) or 0)
    messages = list(st.session_state.get(MESSAGES) or [])[floor:]
    start: int | None = None
    for index, message in enumerate(messages):
        if message.get("role") != "user":
            continue
        if (message.get("content") or "") == question:
            start = index
    if start is None:
        return True
    return not any(message.get("role") == "assistant" for message in messages[start + 1 :])


def _your_turns() -> list[tuple[str, dict]]:
    """User and assistant pairs asked on this step, oldest first."""
    floor = int(st.session_state.get(YOUR_TURN_FLOOR) or 0)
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


def _remember_floor() -> None:
    """The first visit marks where the tour answers end."""
    if YOUR_TURN_FLOOR not in st.session_state:
        st.session_state[YOUR_TURN_FLOOR] = len(st.session_state.get(MESSAGES) or [])


def _settle_status() -> None:
    """A finished look-up must not leave the busy line up."""
    if st.session_state.get(DOC_STATUS) != "answering":
        return
    if (st.session_state.get(QUEUED_QUESTION) or "").strip():
        return
    st.session_state[DOC_STATUS] = "ready"


def _highlight_latest() -> None:
    """Highlight the latest Your turn answer. A refusal clears the mark."""
    for question, message in reversed(_your_turns()):
        sources = list(message.get("sources") or [])
        if not sources:
            _clear_highlight()
            return
        source = sources[0]
        st.session_state["highlight_cleared"] = False
        st.session_state["cited_page_number"] = source.get("page")
        quote = source.get("quote") or source.get("preview") or ""
        st.session_state["cited_page_quote"] = quote
        st.session_state["cited_page_answer"] = str(message.get("content") or "")
        st.session_state[OPEN_PAGE_PREVIEW] = None
        del question
        return
    _clear_highlight()


def _clear_highlight() -> None:
    st.session_state["highlight_cleared"] = True
    st.session_state["cited_page_number"] = None
    st.session_state["cited_page_quote"] = ""
    st.session_state["cited_page_answer"] = ""
    st.session_state[OPEN_PAGE_PREVIEW] = None
