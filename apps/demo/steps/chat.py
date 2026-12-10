"""The chat shared by Ask, Not in the document, and Your turn."""

from __future__ import annotations

import html
import re
import threading
import time

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from answer.attempt import start_or_resume_attempt
from answer.busy_screen import TypingLine
from answer.cite import append_chat_message, save_answer_and_repaint
from answer.cite.answer_text import display_answer_parts, sources_the_answer_uses
from answer.cite.sources_panel import highlighted_quote_html, source_chip_label
from answer.cite.timing import answer_timing_line
from answer.look_up import look_up
from document.page import render_document
from document.viewer import render_pdf_viewer
from question.form import finish_ask
from question.queue import queue_question, user_turn_open
from setup.session_keys import (
    DOC_STATUS,
    INDEXED_DOC_STATS,
    MESSAGES,
    QUEUED_QUESTION,
    YOUR_TURN_FLOOR,
)
from setup.settings import DemoSettings
from shared.models import PageSlots
from shared.page_copy import YOUR_TURN_CHIPS, checked_all_pages_note, visitor_not_found

from .actions import pin_actions

_WAIT = "Looking through the document…"
_EMPTY_YOURS = "Type your question, or try one of these"
_CHIP_SEND = "chat_chip_send"
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*\S)\s*$")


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
    """Your turn. A chip uses the same queue as Send."""
    _settle_status()
    chip = str(st.session_state.pop(_CHIP_SEND, "") or "").strip()
    if chip:
        queue_question(st.session_state, chip)
        st.rerun()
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
        empty=_EMPTY_YOURS,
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
    empty: str,
) -> str | None:
    """Right pane: one chat card, the tip, then the continue button."""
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
        del title
        quiet = not turns and not pending
        with st.container(key="chat_frame"):
            st.markdown(
                _frame_head(quiet=quiet, pulse=bool(scripted and quiet)),
                unsafe_allow_html=True,
            )
            if quiet:
                _paint_empty(empty)
                if suggestions:
                    _paint_chips()
            else:
                _paint_transcript(turns, pending)
            sent = _input_row(field_key, scripted=scripted)
            if suggestions and not quiet:
                _paint_chips()
            st.markdown(_frame_foot(), unsafe_allow_html=True)
        if tip:
            st.markdown(
                f'<p class="app-chat-tip">{html.escape(tip)}</p>',
                unsafe_allow_html=True,
            )
    return sent


def _frame_head(*, quiet: bool, pulse: bool) -> str:
    """Title row. The document icon shows the page pane."""
    quiet_mark = '<div class="app-chat-quiet" hidden></div>' if quiet else ""
    pulse_mark = '<div class="app-send-glow" hidden></div>' if pulse else ""
    return (
        f"{quiet_mark}{pulse_mark}"
        '<div class="app-chat-head">'
        '<span class="app-chat-head__mark" aria-hidden="true">'
        '<svg viewBox="0 0 24 24" width="16" height="16">'
        '<path fill="#fff" d="M5 6.2A2.2 2.2 0 0 1 7.2 4h9.6A2.2 2.2 0 0 1 19 6.2v7.1a2.2 2.2 0 0 1-2.2 2.2H9.2L5.6 19v-12.8z"/>'
        "</svg></span>"
        '<span class="app-chat-head__title">Document Chat</span>'
        '<button type="button" class="app-doc-toggle" aria-label="Show the document">'
        '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">'
        '<path fill="none" stroke="#0F2A44" stroke-width="1.6" '
        'd="M7 3.5h6.5L18 8v11.2a1.3 1.3 0 0 1-1.3 1.3H7.3A1.3 1.3 0 0 1 6 19.2V4.8A1.3 1.3 0 0 1 7.3 3.5z"/>'
        '<path fill="none" stroke="#0F2A44" stroke-width="1.6" d="M13.2 3.8V8H17.4"/>'
        "</svg></button></div>"
    )


def _frame_foot() -> str:
    """Model line inside the card, under a hairline."""
    return (
        '<div class="app-chat-foot">'
        '<span class="app-chat-foot__spark" aria-hidden="true">'
        '<svg viewBox="0 0 16 16" width="14" height="14">'
        '<path fill="#14A3A3" d="M8 0.6 9.3 6.7 15.4 8 9.3 9.3 8 15.4 6.7 9.3 0.6 8 6.7 6.7z"/>'
        "</svg></span>"
        '<span class="app-chat-foot__name">Claude</span>'
        '<span class="app-chat-foot__dot" aria-hidden="true">·</span>'
        '<span class="app-chat-foot__note">only the relevant passages go to the AI</span>'
        "</div>"
    )


def _paint_empty(line: str) -> None:
    """Centered prompt. The question itself stays in the input."""
    with st.container(border=False, key="tour_chat"):
        st.markdown(
            '<div class="app-chat" data-chat-count="0" data-chat-phase="done" hidden></div>'
            '<div class="app-chat-empty">'
            '<span class="app-chat-empty__icon" aria-hidden="true">?</span>'
            f"<p>{html.escape(line)}</p></div>",
            unsafe_allow_html=True,
        )


def _paint_transcript(
    turns: list[tuple[str, dict]],
    pending: str | None,
) -> None:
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
            st.markdown(_bubble(question), unsafe_allow_html=True)
            st.markdown(_answer_bubble(question, message), unsafe_allow_html=True)
        if pending:
            st.markdown(_bubble(pending), unsafe_allow_html=True)
            st.markdown(
                f'<div class="app-chat-wait" role="status">{html.escape(_WAIT)}</div>',
                unsafe_allow_html=True,
            )


def _paint_chips() -> None:
    """The same questions a visitor can type. Each chip queues one send."""
    with st.container(key="suggest_chips"):
        for step in YOUR_TURN_CHIPS:
            st.button(
                step["label"],
                key=f"chip_{step['label']}",
                on_click=_stage_chip,
                args=(step["question"],),
            )


def _stage_chip(question: str) -> None:
    """Hold the chip until the next run, then Send's queue takes it."""
    st.session_state[_CHIP_SEND] = question


def _answer_bubble(question: str, message: dict) -> str:
    """One white bubble: lead, body, page pill, then source and timing once."""
    answer = str(message.get("content") or "")
    sources = list(message.get("sources") or [])
    stats = st.session_state.get(INDEXED_DOC_STATS) or {}
    page_count = int(stats.get("text_pages") or stats.get("pages") or 0)
    blank = int(stats.get("blank_pages") or 0) > 0
    not_found = visitor_not_found(answer, question, refusal=bool(message.get("refusal")))
    shown = [] if not_found else sources_the_answer_uses(sources, answer)
    quote = (shown[0].get("preview") if shown else "") or ""
    _, body = display_answer_parts(answer, quote)
    if not_found:
        body = not_found
    parts = [_body_html(body)]
    if shown:
        page = html.escape(str(shown[0].get("page") or ""), quote=True)
        label = html.escape(source_chip_label(shown[0]))
        parts.append(
            f'<button type="button" class="app-page-badge" data-pdf-jump="{page}">{label}</button>'
        )
    parts.append(_foot_html(question, message, shown, page_count, blank, bool(not_found)))
    return f'<div class="app-answer-bubble">{"".join(parts)}</div>'


def _body_html(body: str) -> str:
    """Bold the short first line. Bullets only when the text is already a list."""
    blocks = [part.strip() for part in re.split(r"\n\s*\n", (body or "").strip()) if part.strip()]
    if not blocks:
        return ""
    html_parts: list[str] = []
    rest = blocks
    first_lines = [line.strip() for line in blocks[0].splitlines() if line.strip()]
    if len(blocks) > 1 and len(first_lines) == 1 and not _BULLET_RE.match(first_lines[0]):
        html_parts.append(f'<p class="app-answer-bubble__lead">{html.escape(first_lines[0])}</p>')
        rest = blocks[1:]
    for block in rest:
        html_parts.append(_block_html(block))
    return "".join(html_parts)


def _block_html(block: str) -> str:
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    items = [_BULLET_RE.match(line) for line in lines]
    if lines and all(items):
        lis = "".join(f"<li>{html.escape(match.group(1))}</li>" for match in items if match)
        return f'<ul class="app-answer-bubble__list">{lis}</ul>'
    return "".join(f"<p>{html.escape(line)}</p>" for line in lines)


def _foot_html(
    question: str,
    message: dict,
    shown: list[dict],
    page_count: int,
    blank: bool,
    refusal: bool,
) -> str:
    """Show source, when there is a passage, and this answer's timing once."""
    caption = answer_timing_line(message.get("timing"), developer_mode=False)
    safe_q = html.escape(question, quote=True)
    timing = (
        f'<span class="app-answer-foot__dot" aria-hidden="true">·</span>'
        f'<span class="app-timing--chat" data-ask-timing="1" data-ask-question="{safe_q}">'
        f"{html.escape(caption)}</span>"
        if caption
        else ""
    )
    if shown:
        quote = highlighted_quote_html(
            shown[0].get("preview") or "",
            str(message.get("content") or ""),
        )
        return (
            '<div class="app-answer-foot">'
            '<details class="app-source-more"><summary>Show source</summary>'
            f'<blockquote class="app-inline-quote">{quote}</blockquote></details>'
            f"{timing}</div>"
        )
    note = html.escape(checked_all_pages_note(page_count, any_blank=blank)) if refusal else ""
    if note:
        return (
            '<div class="app-answer-foot">'
            f'<span class="app-answer-foot__note">{note}</span>'
            f"{timing}</div>"
        )
    return f'<div class="app-answer-foot">{timing}</div>' if timing else ""


def _input_row(field_key: str, *, scripted: str | None) -> str | None:
    """One field. Send sits inside it and uses the form submit."""
    form_key = f"chat_form_{field_key}"
    if scripted:
        st.session_state[field_key] = scripted
    with st.form(form_key, border=False, clear_on_submit=scripted is None):
        text = st.text_input(
            "Question",
            key=field_key,
            label_visibility="collapsed",
            disabled=scripted is not None,
            placeholder="Ask about this document",
        )
        sent = st.form_submit_button(
            "Send",
            type="primary",
            disabled=scripted is not None and _has_reply(scripted, 0),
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
