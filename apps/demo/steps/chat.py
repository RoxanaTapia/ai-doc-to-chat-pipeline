"""The chat shared by Ask, Not in the document, and Your turn."""

from __future__ import annotations

import html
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
    QUEUED_QUESTION,
    UPLOADED_PDF_BYTES,
    YOUR_TURN_FLOOR,
)
from setup.settings import DemoSettings
from shared.models import PageSlots
from shared.page_copy import YOUR_TURN_CHIPS

from .actions import pin_actions

_MODEL = "Claude · only the relevant passages go to the AI"
_WAIT = "Looking through the document…"


def render_scripted_chat(
    *,
    settings: DemoSettings,
    show_sidebar: bool,
    step: int,
    question: str,
    intro: str,
    tip: str | None,
    field_key: str,
) -> None:
    """One prefilled question. Send is the only way to ask it."""
    _settle_status()
    pending = _pending(question, floor=0)
    turns = [pair for pair in _pairs(0) if pair[0] == question][-1:]
    sent = _paint_pane(
        step=step,
        title=None,
        turns=turns,
        pending=pending,
        tip=tip if turns and not pending else None,
        suggestions=False,
        field_key=field_key,
        scripted=question,
        empty=intro,
    )
    if sent:
        queue_question(st.session_state, question)
        st.rerun()
    run_lookup(settings=settings, show_sidebar=show_sidebar, only=question, floor=0)


def render_open_chat(
    *,
    settings: DemoSettings,
    show_sidebar: bool,
    step: int,
) -> None:
    """Your turn. Suggestions live in the empty frame, then stay gone."""
    _settle_status()
    floor = int(st.session_state.get(YOUR_TURN_FLOOR) or 0)
    pending = _pending(None, floor=floor)
    sent = _paint_pane(
        step=step,
        title="Your turn",
        turns=_pairs(floor),
        pending=pending,
        tip=None,
        suggestions=True,
        field_key="your_box",
        scripted=None,
        empty="Type your question, or try one of these",
    )
    if sent:
        queue_question(st.session_state, sent)
        st.rerun()
    run_lookup(settings=settings, show_sidebar=show_sidebar, only=None, floor=floor)


def run_lookup(
    *,
    settings: DemoSettings,
    show_sidebar: bool,
    only: str | None,
    floor: int,
) -> None:
    """Look up the queued question without painting any other step."""
    question = (st.session_state.get(QUEUED_QUESTION) or "").strip()
    if not question:
        return
    if only and question != only:
        return
    if not _still_open(question, floor):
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


def _paint_pane(
    *,
    step: int,
    title: str | None,
    turns: list[tuple[str, dict]],
    pending: str | None,
    tip: str | None,
    suggestions: bool,
    field_key: str,
    scripted: str | None,
    empty: str | None,
) -> str | None:
    """Right pane: one framed chat, the model line, then the continue button."""
    left, right = st.columns([5, 6], gap="medium")
    with left:
        render_pdf_viewer()
    with right:
        st.markdown(
            '<div class="app-pane-right" hidden></div>'
            '<div class="app-chat-pane" hidden></div>',
            unsafe_allow_html=True,
        )
        pin_actions(step)
        if title:
            st.markdown('<div class="app-your-turn" hidden></div>', unsafe_allow_html=True)
            st.title(title)
        quiet = not turns and not pending
        with st.container(key="chat_frame"):
            st.markdown('<div class="app-chat-frame" hidden></div>', unsafe_allow_html=True)
            if scripted and quiet:
                st.markdown('<div class="app-send-glow" hidden></div>', unsafe_allow_html=True)
            _paint_transcript(
                turns,
                pending,
                empty=empty if quiet else None,
                suggestions=suggestions and quiet,
            )
            sent = _input_row(field_key, scripted=scripted)
        note = f'<p class="app-chat-model">{html.escape(_MODEL)}</p>'
        if tip:
            note += f'<p class="app-chat-tip">{html.escape(tip)}</p>'
        st.markdown(note, unsafe_allow_html=True)
    return sent


def _paint_transcript(
    turns: list[tuple[str, dict]],
    pending: str | None,
    *,
    empty: str | None,
    suggestions: bool,
) -> None:
    """User bubbles on the right, answer cards on the left, oldest first."""
    count = len(turns) + (1 if pending else 0)
    phase = "wait" if pending else "done"
    with st.container(height=240, border=False, key="tour_chat"):
        st.markdown(
            f'<div class="app-chat" data-chat-count="{count}" data-chat-phase="{phase}" hidden></div>',
            unsafe_allow_html=True,
        )
        if not turns and not pending:
            if empty:
                st.markdown(
                    f'<p class="app-chat-empty">{html.escape(empty)}</p>',
                    unsafe_allow_html=True,
                )
            if suggestions:
                for step in YOUR_TURN_CHIPS:
                    st.button(
                        step["label"],
                        key=f"chip_{step['label']}",
                        on_click=queue_question,
                        args=(st.session_state, step["question"]),
                    )
            return
        for question, message in turns:
            st.markdown(_bubble(question), unsafe_allow_html=True)
            _paint_card(question, message)
        if pending:
            st.markdown(_bubble(pending), unsafe_allow_html=True)
            st.markdown(
                f'<div class="app-chat-wait" role="status">{html.escape(_WAIT)}</div>',
                unsafe_allow_html=True,
            )
        st.markdown('<div class="app-chat-spacer" aria-hidden="true"></div>', unsafe_allow_html=True)


def _paint_card(question: str, message: dict) -> None:
    """Answer, page badge, quote, then the timing line. The question is not repeated."""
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
        meta_last=True,
        compact_quote=True,
    )


def _input_row(field_key: str, *, scripted: str | None) -> str | None:
    """The question and Send on one row. A scripted step keeps its own words."""
    form_key = f"chat_form_{field_key}"
    if scripted:
        st.session_state[field_key] = scripted
    with st.form(form_key, border=False, clear_on_submit=scripted is None):
        field, button = st.columns([6, 1.25], gap="small")
        with field:
            text = st.text_input(
                "Question",
                key=field_key,
                label_visibility="collapsed",
                disabled=scripted is not None,
                placeholder="Ask about this document",
            )
        with button:
            sent = st.form_submit_button(
                "Send",
                type="primary",
                disabled=scripted is not None and _has_reply(scripted, 0),
                use_container_width=True,
            )
    if not sent:
        return None
    if scripted:
        return scripted
    cleaned = (text or "").strip()
    return cleaned or None


def _bubble(question: str) -> str:
    safe = html.escape(question)
    return f'<div class="app-you-ask"><p class="app-you-ask__q">{safe}</p></div>'


def _pending(only: str | None, *, floor: int) -> str | None:
    question = (st.session_state.get(QUEUED_QUESTION) or "").strip()
    if not question or not _still_open(question, floor):
        return None
    if only and question != only:
        return None
    return question


def _has_reply(question: str, floor: int) -> bool:
    return not _still_open(question, floor)


def _still_open(question: str, floor: int) -> bool:
    """True until this slice of the transcript has a reply for the question."""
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


def _pairs(floor: int) -> list[tuple[str, dict]]:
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


def _settle_status() -> None:
    if st.session_state.get(DOC_STATUS) != "answering":
        return
    if (st.session_state.get(QUEUED_QUESTION) or "").strip():
        return
    st.session_state[DOC_STATUS] = "ready"
