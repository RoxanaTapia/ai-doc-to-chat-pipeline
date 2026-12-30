"""Tour, answer_card: the chat transcript and the capture storyboard."""

from __future__ import annotations

import html
import re

import streamlit as st

from ai_doc.rag.answer.checks import INSUFFICIENT_CONTEXT_ANSWER, is_insufficient_answer
from document.status import document_is_indexed
from setup.dev_switches import storyboard_requested
from setup.session import (
    ASK_PAINT_ID,
    MESSAGES,
    OPEN_PAGE_PREVIEW,
)
from tour.copy.pick_sentence import checked_all_pages_note, visitor_dash, visitor_not_found
from tour.copy.sentences import STARTER_CHIPS

from .answer_text import display_answer_parts, question_preview, sources_the_answer_uses
from .timing import answer_timing_line, live_timing_html

# How many chat turns stay on screen. Older turns drop off the front.
MAX_CHAT_MESSAGES = 40


def seed_capture_storyboard() -> None:
    """Paint the walkthrough answers for stills. Off unless the capture switch is set."""
    if not storyboard_requested():
        return
    if st.session_state[MESSAGES] or not document_is_indexed():
        return
    for question, answer, sources in _storyboard_turns():
        append_chat_message("user", question)
        append_chat_message("assistant", answer, sources=sources or None, for_question=question)


def _storyboard_turns() -> tuple[tuple[str, str, list[dict]], ...]:
    term = (
        "This Agreement shall remain in effect for a period of three (3) years "
        "from the date of signing."
    )
    law = (
        "This Agreement shall be governed by the laws of Spain. "
        "Any dispute arising hereunder shall be resolved exclusively in the courts of Madrid."
    )
    term_source = {"page": 2, "section": "4", "preview": f"Section 4 - Term {term}", "score": "N/A"}
    law_source = {
        "page": 3,
        "section": "7",
        "preview": f"Section 7 - Governing Law {law}",
        "score": "N/A",
    }
    return (
        (STARTER_CHIPS[0]["question"], f"3 years\n\n{term}", [term_source]),
        (STARTER_CHIPS[1]["question"], f"Spain / Madrid\n\n{law}", [law_source]),
        (STARTER_CHIPS[2]["question"], INSUFFICIENT_CONTEXT_ANSWER, []),
    )


def append_chat_message(
    role: str,
    content: str,
    *,
    sources: list[dict] | None = None,
    timing: dict[str, float] | None = None,
    for_question: str | None = None,
) -> None:
    """Append a chat message and prune old history."""
    message = {"role": role, "content": content}
    if sources:
        message["sources"] = sources
    if role == "assistant":
        message["refusal"] = bool(is_insufficient_answer(content, for_question))
    if role == "assistant" and timing and timing.get("total_ms", 0) > 0:
        message["timing"] = {
            "total_ms": timing["total_ms"],
            "retrieval_ms": timing.get("retrieval_ms", 0.0),
            "generation_ms": timing.get("generation_ms", 0.0),
        }
    if role == "assistant" and for_question:
        message["for_question"] = question_preview(for_question)
    if role == "assistant":
        # Stable card id. The turn index repeats once history is at the cap.
        st.session_state[ASK_PAINT_ID] = int(st.session_state.get(ASK_PAINT_ID) or 0) + 1
        message["paint_id"] = st.session_state[ASK_PAINT_ID]
    st.session_state[MESSAGES].append(message)
    if len(st.session_state[MESSAGES]) > MAX_CHAT_MESSAGES:
        st.session_state[MESSAGES] = st.session_state[MESSAGES][-MAX_CHAT_MESSAGES:]


_SECTION_IN_PREVIEW_RE = re.compile(r"(?i)\bsection\s+(\d+)\b")
_SKIP_SECTION_TITLES = frozenset({"preamble", "notes", "section"})


def collapsed_turn_label(question: str, sources: list[dict] | None, answer: str) -> str:
    """One line: the question, and the page badge when the answer has one."""
    shown = sources_the_answer_uses(sources or [], answer)
    badge = source_chip_label(shown[0]) if shown else ""
    text = (question or "").strip() or "Answer"
    if badge:
        return f"{text} · {badge}"
    return text


def render_answer_card(
    *,
    question: str,
    answer: str,
    sources: list[dict] | None,
    refusal: bool | None = None,
    expanded: bool = False,
    timing: dict[str, float] | None = None,
    page_count: int = 0,
    any_blank_pages: bool = False,
    pdf_bytes: bytes | None = None,
    card_key: str = "0",
    show_question: bool = True,
    page_jump: bool = False,
    meta_last: bool = False,
    compact_quote: bool = False,
) -> None:
    """Muted question, the answer in body text, page badge, or a calm refusal.

    Story: one finished turn becomes one card the visitor can check.
    Steps: the question, then a refusal or the answer with its source chips.
    Downstream: the transcript paints these newest first.
    """
    is_refusal = bool(refusal) or is_insufficient_answer(answer, question)
    marker = "app-answer-card--refusal" if is_refusal else "app-answer-card"
    card_kind = "refusal_card" if is_refusal else "answer_card"
    with st.container(key=f"{card_kind}_{card_key}"):
        if show_question:
            st.markdown(
                f'<p class="app-answer-q {marker}">{html.escape(question)}</p>',
                unsafe_allow_html=True,
            )
        if is_refusal:
            _paint_refusal_body(
                question=question,
                page_count=page_count,
                any_blank_pages=any_blank_pages,
            )
        else:
            _paint_answer_body(
                question=question,
                answer=answer,
                sources=sources,
                expanded=expanded,
                timing=timing,
                pdf_bytes=pdf_bytes,
                card_key=card_key,
                page_jump=page_jump,
                meta_last=meta_last,
                compact_quote=compact_quote,
            )


def _paint_refusal_body(*, question: str, page_count: int, any_blank_pages: bool) -> None:
    """The calm not-found line, the pages it searched, and the live timing line."""
    message = visitor_not_found("", question, refusal=True) or ""
    st.markdown(
        f'<p class="app-not-found">{html.escape(message)}</p>',
        unsafe_allow_html=True,
    )
    note = checked_all_pages_note(page_count, any_blank=any_blank_pages)
    st.markdown(
        f'<p class="app-no-sources">{html.escape(note)}</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        live_timing_html(question),
        unsafe_allow_html=True,
    )


def _paint_answer_body(
    *,
    question: str,
    answer: str,
    sources: list[dict] | None,
    expanded: bool,
    timing: dict[str, float] | None,
    pdf_bytes: bytes | None,
    card_key: str,
    page_jump: bool = False,
    meta_last: bool = False,
    compact_quote: bool = False,
) -> None:
    """Escaped body, then the source chips. The timing line can follow them."""
    shown = sources_the_answer_uses(sources or [], answer)
    quote = (shown[0].get("preview") if shown else "") or ""
    _, body = display_answer_parts(answer, quote)
    timing_html = _timing_html(question, timing)
    if body:
        st.markdown(html.escape(body), unsafe_allow_html=True)
    if timing_html and not meta_last:
        st.markdown(timing_html, unsafe_allow_html=True)
    if shown:
        _render_inline_sources(
            shown,
            expanded=expanded,
            card_key=card_key,
            answer=answer,
            page_jump=page_jump,
            compact_quote=compact_quote,
        )
    if timing_html and meta_last:
        st.markdown(timing_html, unsafe_allow_html=True)


def _timing_html(question: str, timing: dict[str, float] | None) -> str:
    """The Answered-in line. Empty when this reply has no clock."""
    timing_line = answer_timing_line(timing)
    if timing_line:
        return live_timing_html(question, timing_line)
    return live_timing_html(question)


def highlighted_quote_html(quote: str, answer: str) -> str:
    """The passage as text, with the sentence the answer uses marked.

    Story: the quote sits under the answer so it can be read without a thumbnail.
    Steps: match the copy's dash, then mark the cited sentence.
    """
    text = visitor_dash(quote or "")
    sentence = _cited_sentence(text, answer)
    if not sentence or sentence not in text:
        return html.escape(text)
    start = text.find(sentence)
    end = start + len(sentence)
    return (
        html.escape(text[:start])
        + f'<mark class="app-quote-hit">{html.escape(sentence)}</mark>'
        + html.escape(text[end:])
    )


def _cited_sentence(quote: str, answer: str) -> str:
    """The longest answer sentence that is printed in the quote."""
    best = ""
    for piece in re.split(r"(?<=[.!?])\s+", answer or ""):
        cleaned = " ".join(piece.split()).strip(" -*•")
        if len(cleaned) < 24 or cleaned not in quote:
            continue
        if len(cleaned) > len(best):
            best = cleaned
    return best


def _render_inline_sources(
    sources: list[dict],
    *,
    expanded: bool,
    card_key: str = "0",
    answer: str = "",
    page_jump: bool = False,
    compact_quote: bool = False,
) -> None:
    """Source chip and the readable quote. The chip opens the page sheet."""
    if not sources:
        return
    if compact_quote:
        for source in sources[:1]:
            _render_compact_source(source, answer)
        return
    visible = sources if expanded else sources[:1]
    for source_idx, source in enumerate(visible):
        _render_page_badge(source, key=f"{card_key}_{source_idx}", page_jump=page_jump)
        quote = highlighted_quote_html(source.get("preview") or "", answer)
        st.markdown(
            f'<blockquote class="app-inline-quote">{quote}</blockquote>',
            unsafe_allow_html=True,
        )
    extra = sources[len(visible) :]
    if extra and not expanded:
        with st.expander("More pages", expanded=False):
            for source_idx, source in enumerate(extra, start=len(visible)):
                _render_page_badge(source, key=f"{card_key}_{source_idx}", page_jump=page_jump)
                quote = highlighted_quote_html(source.get("preview") or "", answer)
                st.markdown(
                    f'<blockquote class="app-inline-quote">{quote}</blockquote>',
                    unsafe_allow_html=True,
                )


def _preview_id(source: dict, *, key: str) -> str:
    """Stable id for this badge. The quote prefix keeps two chips on one page apart."""
    return f"{key}:{source.get('page')}:{source.get('preview', '')[:40]}"


def _render_compact_source(source: dict, answer: str) -> None:
    """Page badge, two lines of the passage, and a toggle that stays in the browser."""
    page = html.escape(str(source.get("page") or ""), quote=True)
    label = html.escape(source_chip_label(source))
    quote = highlighted_quote_html(source.get("preview") or "", answer)
    st.markdown(
        f'<div class="app-source">'
        f'<button type="button" class="app-page-badge" data-pdf-jump="{page}">{label}</button>'
        f'<details class="app-source-more">'
        f"<summary>Show source</summary>"
        f'<blockquote class="app-inline-quote">{quote}</blockquote>'
        f"</details></div>",
        unsafe_allow_html=True,
    )


def _render_page_badge(source: dict, *, key: str, page_jump: bool = False) -> None:
    """The PAGE badge. Opening it shows the page in the sheet, not in this tab."""
    if page_jump:
        page = html.escape(str(source.get("page") or ""), quote=True)
        label = html.escape(source_chip_label(source))
        st.markdown(
            f'<button type="button" class="app-page-badge" data-pdf-jump="{page}">{label}</button>',
            unsafe_allow_html=True,
        )
        return
    preview_id = _preview_id(source, key=key)
    if st.button(
        source_chip_label(source),
        key=f"preview_{key}",
        help="Open this page with the passage highlighted.",
        on_click=_toggle_page_preview,
        args=(preview_id,),
    ):
        st.rerun()


def source_chip_label(source: dict) -> str:
    """Visitor chip: page, and the section when the excerpt has one."""
    page = source.get("page", "N/A")
    section = str(source.get("section") or "").strip()
    if not section.isdigit():
        found = _SECTION_IN_PREVIEW_RE.search(source.get("preview") or "")
        section = found.group(1) if found else ""
    if section.isdigit():
        return f"Page {page} · Section {section}"
    title = str(source.get("section_title") or "").strip()
    if title and title.lower() not in _SKIP_SECTION_TITLES and "." not in title:
        return f"Page {page} · {title}"
    return f"Page {page}"


def _toggle_page_preview(preview_id: str) -> None:
    """Open or close this page. on_click runs before any ask rerun can skip the button."""
    current = st.session_state.get(OPEN_PAGE_PREVIEW)
    st.session_state[OPEN_PAGE_PREVIEW] = None if current == preview_id else preview_id
