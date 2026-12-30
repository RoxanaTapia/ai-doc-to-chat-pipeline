"""Tour, answer_card: chat history, stills, and the helpers the bubble uses."""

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
)
from tour.copy.pick_sentence import visitor_dash
from tour.copy.sentences import STARTER_CHIPS

from .answer_text import question_preview, sources_the_answer_uses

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
