"""The chat shared by Ask, Not in the document, and Your turn."""

from __future__ import annotations

import html
import os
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
from shared.page_copy import (
    YOUR_TURN_CHIPS,
    answered_questions,
    checked_all_pages_note,
    visitor_not_found,
)

from .actions import pin_actions
from .panes import cite_question, clear_highlight

_WAIT = "Reading the document"
_EMPTY_YOURS = "Type your own question below"
_TIP_CLOSED = "chat_tip_closed"
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*\S)\s*$")
_ABBREV_RE = re.compile(r"(?i)^(?:e\.g|i\.e|sec|mr|mrs|ms|dr|no|fig|vs|etc|approx|jr|sr|st)\.$")
_REST_CLAMP = 180


def render_scripted_chat(
    *,
    settings: DemoSettings,
    show_sidebar: bool,
    step: int,
    question: str,
    intro: str,
    tip: str | None,
    field_key: str,
    highlight: str = "cite",
) -> None:
    """One prefilled question. Send is the only way to ask it."""
    _settle_status()
    with st.container(key="pane_row"):
        _tour_panes(
            settings=settings,
            show_sidebar=show_sidebar,
            step=step,
            field_key=field_key,
            scripted=question,
            intro=intro,
            tip=tip,
            suggestions=False,
            floor=0,
            highlight=highlight,
        )


def render_open_chat(
    *,
    settings: DemoSettings,
    show_sidebar: bool,
    step: int,
) -> None:
    """Your turn. Suggestions are a list, not buttons."""
    _settle_status()
    floor = int(st.session_state.get(YOUR_TURN_FLOOR) or 0)
    with st.container(key="pane_row"):
        _tour_panes(
            settings=settings,
            show_sidebar=show_sidebar,
            step=step,
            field_key="your_box",
            scripted=None,
            intro=_EMPTY_YOURS,
            tip=None,
            suggestions=True,
            floor=floor,
            highlight="latest",
        )


@st.fragment(key="tour_panes")
def _tour_panes(
    *,
    settings: DemoSettings,
    show_sidebar: bool,
    step: int,
    field_key: str,
    scripted: str | None,
    intro: str,
    tip: str | None,
    suggestions: bool,
    floor: int,
    highlight: str,
) -> None:
    """The two panes. A click here reruns this fragment, not the whole page.

    Next stays outside, so a step change still reruns the script.
    """
    _sync_page(highlight, scripted or "", floor)
    pending = _pending(scripted, floor=floor)
    if scripted:
        turns = [pair for pair in _pairs(0) if pair[0] == scripted][-1:]
    else:
        turns = _pairs(floor)
    sent = _paint_pane(
        step=step,
        turns=turns,
        pending=pending,
        tip=tip if turns and not pending else None,
        suggestions=suggestions,
        field_key=field_key,
        scripted=scripted,
        empty=intro,
    )
    if sent:
        queue_question(st.session_state, sent)
        _rerun_fragment_or_app()
    run_lookup(settings=settings, show_sidebar=show_sidebar, only=scripted, floor=floor)


def _rerun_fragment_or_app() -> None:
    """Stay inside the pane fragment. A full script run still reruns the page."""
    ctx = get_script_run_ctx()
    if ctx is not None and ctx.fragment_ids_this_run:
        st.rerun(scope="fragment")
    st.rerun()


def _sync_page(highlight: str, question: str, floor: int) -> None:
    """Mark the cited page before the viewer paints, including on a fragment rerun."""
    if highlight == "clear":
        clear_highlight(close_sheet=True)
        return
    if highlight == "latest":
        _highlight_latest(floor)
        return
    if question and question in answered_questions(st.session_state.get(MESSAGES)):
        cite_question(question)
        return
    cite_question("")


def _highlight_latest(floor: int) -> None:
    """Highlight the latest open-chat answer. A refusal clears the mark."""
    from setup.session_keys import OPEN_PAGE_PREVIEW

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
    if latest is None or not list(latest.get("sources") or []):
        clear_highlight(close_sheet=True)
        return
    source = list(latest.get("sources") or [])[0]
    st.session_state["highlight_cleared"] = False
    st.session_state["cited_page_number"] = source.get("page")
    quote = source.get("quote") or source.get("preview") or ""
    st.session_state["cited_page_quote"] = quote
    st.session_state["cited_page_answer"] = str(latest.get("content") or "")
    st.session_state[OPEN_PAGE_PREVIEW] = None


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
    # The smoke server holds this beat so the typing bubble can be measured.
    if os.getenv("DEMO_HOLD_WAIT") == "1":
        time.sleep(0.6)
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
    turns: list[tuple[str, dict]],
    pending: str | None,
    tip: str | None,
    suggestions: bool,
    field_key: str,
    scripted: str | None,
    empty: str,
) -> str | None:
    """Right pane: one chat card, the tip, and the model menu. Next sits under the row."""
    left, right = st.columns([5, 6], gap="medium")
    with left:
        render_pdf_viewer()
    with right:
        st.markdown(
            '<div class="app-pane-right" hidden></div><div class="app-chat-pane" hidden></div>',
            unsafe_allow_html=True,
        )
        pin_actions(step)
        quiet = not turns and not pending
        with st.container(key="chat_frame"):
            st.markdown(
                _frame_head(quiet=quiet, pulse=bool(scripted and quiet)),
                unsafe_allow_html=True,
            )
            if tip:
                _paint_tip(tip)
            if quiet:
                _paint_empty(empty, near_input=scripted is None)
            else:
                _paint_transcript(turns, pending)
            if suggestions:
                _paint_suggestions()
            sent = _input_row(field_key, scripted=scripted)
            st.markdown(_frame_foot(), unsafe_allow_html=True)
    return sent


def _bulb() -> str:
    """A small outline lightbulb in teal."""
    return (
        '<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true">'
        '<path fill="none" stroke="#14A3A3" stroke-width="1.6" stroke-linecap="round" '
        'd="M9.2 18h5.6M10.2 21h3.6"/>'
        '<path fill="none" stroke="#14A3A3" stroke-width="1.6" '
        'd="M12 3.2a5.6 5.6 0 0 0-3 10.2c.5.4.8 1 .8 1.6v1.2h4.4'
        'v-1.2c0-.6.3-1.2.8-1.6A5.6 5.6 0 0 0 12 3.2z"/>'
        "</svg>"
    )


def _close_tip() -> None:
    """Hide the tip for this visit. This is not a question."""
    st.session_state[_TIP_CLOSED] = True


def _paint_tip(tip: str) -> None:
    """A bar under the header. Closing it only sets a session flag."""
    if st.session_state.get(_TIP_CLOSED):
        return
    with st.container(key="chat_tip"):
        st.markdown(
            f'<div class="app-tipbar">{_bulb()}<p>{html.escape(tip)}</p></div>',
            unsafe_allow_html=True,
        )
        st.button("×", key="chat_tip_close", on_click=_close_tip)


def _frame_head(*, quiet: bool, pulse: bool) -> str:
    """Title row. The document stays in the pane beside the chat."""
    quiet_mark = '<div class="app-chat-quiet" hidden></div>' if quiet else ""
    pulse_mark = '<div class="app-send-glow" hidden></div>' if pulse else ""
    return (
        f"{quiet_mark}{pulse_mark}"
        '<div class="app-chat-head">'
        '<span class="app-chat-head__mark" aria-hidden="true">'
        '<svg viewBox="0 0 24 24" width="15" height="15">'
        '<path fill="#fff" d="M7 3.2h6.2L18 8v11.4c0 .8-.6 1.4-1.4 1.4'
        'H7.4C6.6 20.8 6 20.2 6 19.4V4.6C6 3.8 6.6 3.2 7.4 3.2z"/>'
        '<path fill="#14A3A3" d="M13 3.4V8h4.6"/>'
        "</svg></span>"
        '<div class="app-chat-head__main">'
        '<span class="app-chat-head__title">Document Chat</span></div>'
        "</div>"
    )


def _spark() -> str:
    """A small teal starburst."""
    return (
        '<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">'
        '<g fill="none" stroke="#14A3A3" stroke-width="1.35" stroke-linecap="round">'
        '<path d="M8 1.1v3.1M8 11.8v3.1M1.1 8h3.1M11.8 8h3.1"/>'
        '<path d="M3.1 3.1l2.2 2.2M10.7 10.7l2.2 2.2M12.9 3.1l-2.2 2.2M5.3 10.7l-2.2 2.2"/>'
        "</g></svg>"
    )


def _frame_foot() -> str:
    """Privacy on the left, a display-only model menu on the right."""
    return (
        '<div class="app-chat-foot">'
        '<span class="app-chat-foot__lead">'
        '<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true">'
        '<rect x="5" y="11" width="14" height="9" rx="1.6" fill="none" '
        'stroke="#5c7384" stroke-width="1.6"/>'
        '<path fill="none" stroke="#5c7384" stroke-width="1.6" d="M8 11V8a4 4 0 0 1 8 0v3"/>'
        "</svg>"
        "<span>Documents stay private · only relevant passages go to the AI</span>"
        "</span>"
        '<details class="app-model">'
        "<summary>"
        f"{_spark()}<span>Claude</span>"
        '<svg viewBox="0 0 16 16" width="12" height="12" aria-hidden="true">'
        '<path fill="none" stroke="#0F2A44" stroke-width="1.6" '
        'stroke-linecap="round" d="M4 6l4 4 4-4"/>'
        "</svg></summary>"
        '<div class="app-model__menu" role="listbox" aria-label="Model">'
        '<p class="is-on" role="option" aria-selected="true">'
        'Claude <span aria-hidden="true">✓</span></p>'
        '<p class="is-off" role="option" aria-disabled="true">'
        "OpenAI <span>available on request</span></p>"
        '<p class="is-off" role="option" aria-disabled="true">'
        "Grok <span>available on request</span></p>"
        "</div></details></div>"
    )


def _paint_empty(line: str, *, near_input: bool = False) -> None:
    """Centered prompt. Your turn sits the line just above the field."""
    klass = "app-chat-empty app-chat-empty--ask" if near_input else "app-chat-empty"
    mark = "" if near_input else '<span class="app-chat-empty__icon" aria-hidden="true">?</span>'
    with st.container(border=False, key="tour_chat"):
        st.markdown(
            '<div class="app-chat" data-chat-count="0" data-chat-phase="done" hidden></div>'
            f'<div class="{klass}">{mark}<p>{html.escape(line)}</p></div>',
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
                '<div class="app-typing" role="status">'
                '<span class="app-typing__dots" aria-hidden="true">'
                "<span></span><span></span><span></span></span>"
                f'<span class="app-typing__label">{html.escape(_WAIT)}</span>'
                "</div>",
                unsafe_allow_html=True,
            )


def _paint_suggestions() -> None:
    """A hover list. The questions are not buttons."""
    lines = "".join(f"<p>{html.escape(step['label'])}</p>" for step in YOUR_TURN_CHIPS)
    st.markdown(
        '<div class="app-suggest">'
        f'<button type="button" class="app-suggest__toggle">{_bulb()}Suggested questions</button>'
        f'<div class="app-suggest__pop" role="note">{lines}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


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
    """First sentence is the lead. The rest stays smaller, clamped when it is long."""
    blocks = [part.strip() for part in re.split(r"\n\s*\n", (body or "").strip()) if part.strip()]
    if not blocks:
        return ""
    if all(_is_bullet_block(block) for block in blocks):
        return "".join(_block_html(block) for block in blocks)
    prose = " ".join(block for block in blocks if not _is_bullet_block(block))
    lead, rest = _lead_and_rest(prose)
    parts: list[str] = []
    if lead:
        parts.append(f'<p class="app-answer-bubble__lead">{html.escape(lead)}</p>')
    if rest:
        parts.append(_rest_html(rest))
    parts.extend(_block_html(block) for block in blocks if _is_bullet_block(block))
    return "".join(parts)


def _is_bullet_block(text: str) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return bool(lines) and all(_BULLET_RE.match(line) for line in lines)


def _lead_and_rest(text: str) -> tuple[str, str]:
    """Split after the first real sentence. Skip abbreviations and decimals."""
    raw = " ".join((text or "").split())
    if not raw:
        return "", ""
    for index, char in enumerate(raw):
        if char not in ".!?":
            continue
        if char == "." and _is_decimal(raw, index):
            continue
        if char == "." and _is_abbrev(raw, index):
            continue
        rest = raw[index + 1 :]
        if not rest.strip():
            return raw, ""
        if re.match(r"\s+\S", rest) and rest.lstrip()[:1].isupper():
            return raw[: index + 1].strip(), rest.strip()
    return raw, ""


def _is_decimal(text: str, index: int) -> bool:
    return (
        index > 0
        and index + 1 < len(text)
        and text[index - 1].isdigit()
        and text[index + 1].isdigit()
    )


def _is_abbrev(text: str, index: int) -> bool:
    start = index
    while start > 0 and (text[start - 1].isalpha() or text[start - 1] == "."):
        start -= 1
    return _ABBREV_RE.match(text[start : index + 1]) is not None


def _rest_html(rest: str) -> str:
    """Clamp a long remainder. Show more opens in the page, with no rerun."""
    safe = html.escape(rest)
    if len(rest) <= _REST_CLAMP:
        return f'<p class="app-answer-bubble__rest">{safe}</p>'
    return (
        '<div class="app-answer-rest">'
        f'<p class="app-answer-bubble__rest app-answer-bubble__rest--clamp">{safe}</p>'
        '<details class="app-answer-more"><summary>Show more</summary></details>'
        "</div>"
    )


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
