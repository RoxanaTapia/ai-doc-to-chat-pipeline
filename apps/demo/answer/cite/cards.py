"""Phase D, cite: the finished answer cards, the chat transcript, and the error banner."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from ai_doc.rag.answer.checks import INSUFFICIENT_CONTEXT_ANSWER, is_insufficient_answer
from answer.cite.proof_panel import render_page_sheet
from answer.dev_panels import render_eval_context_panel, render_source_checklist
from document.status import document_is_indexed, paint_status, ready_message
from setup.dev_switches import storyboard_requested
from setup.session_keys import (
    ANSWER_HISTORY_CLEARED,
    ASK_PAINT_ID,
    CURRENT_FILE,
    DEVELOPER_MODE,
    DOC_STATUS,
    INDEXED_DOC_STATS,
    LAST_GENERATION_ERROR,
    MESSAGES,
    UPLOADED_PDF_BYTES,
)
from setup.settings import MAX_CHAT_MESSAGES, load_demo_settings
from shared.page_chrome import render_booking_cta
from shared.page_copy import STARTER_CHIPS, booking_url

from .answer_text import dev_panel_title, paired_turns, question_preview
from .sources_panel import collapsed_turn_label, render_answer_card

BOOKING_CTA_MIN_ANSWERS = 3


@dataclass(frozen=True)
class CardPage:
    """What every card needs to know about the indexed document."""

    page_count: int
    any_blank_pages: bool
    pdf_bytes: bytes | None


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


def paint_one_question(question: str) -> None:
    """Paint a single stored answer, open, and skip every other turn.

    Story: a scripted step shows only the question it just asked.
    Steps: find that turn and paint it as the open card.
    Downstream: the document pane reads the same sources for the highlight.
    """
    turns = paired_turns(st.session_state.get(MESSAGES) or [])
    page = _card_page()
    for turn_idx, (user_msg, assistant_msg) in enumerate(turns):
        asked = (user_msg or {}).get("content") or assistant_msg.get("for_question") or ""
        if asked != question:
            continue
        _paint_turn(
            user_msg=user_msg,
            assistant_msg=assistant_msg,
            newest=True,
            turn_number=turn_idx + 1,
            page=page,
            show_booking=False,
        )
        _paint_done_marker(int(st.session_state.get(ASK_PAINT_ID) or 0))
        return


def paint_idle_answers(
    *,
    answers_slot,
    status_slot,
    query: str | None,
    since: int | None = None,
    only_latest: bool = False,
) -> None:
    """Paint the finished cards, then release the busy line.

    Newest answer first so the last reply stays on screen without iframe
    scroll. The ask path reruns before it reaches here. A resume paints
    earlier cards up front, so this fill is the idle pass.
    """
    with answers_slot.container():
        _fill_answer_cards(since=since, only_latest=only_latest)
    # The sheet is a sibling of the cards, so opening it does not move the chat.
    render_page_sheet()

    # Cards are on screen; only now drop the busy line back to the document ready line.
    if st.session_state.get(DOC_STATUS) == "answering" and not (query and str(query).strip()):
        paint_status(
            status_slot,
            "ready",
            ready_message(st.session_state[CURRENT_FILE] or "Document"),
        )


def _fill_answer_cards(*, since: int | None = None, only_latest: bool = False) -> None:
    """Paint finished cards, oldest first.

    Story: the transcript stays in order, newest at the bottom.
    Steps: read the page facts, paint each turn, then the done marker.
    Downstream: ``ask_pending.js`` clears the busy line once it sees
    ``app-ask-done`` with the new ask id.
    """
    messages = list(st.session_state[MESSAGES] or [])
    if since:
        messages = messages[since:]
    turns = paired_turns(messages)
    hidden: list = []
    if only_latest and len(turns) > 1:
        hidden = turns[:-1]
        turns = turns[-1:]
    page = _card_page()
    assistant_count = sum(1 for message in messages if message.get("role") == "assistant")
    st.session_state[ANSWER_HISTORY_CLEARED] = False
    ask_paint_id = int(st.session_state.get(ASK_PAINT_ID) or 0)
    # Step 1: one card per turn, oldest first. The last one stays open.
    if hidden:
        with st.container(key="older_answers"):
            for turn_idx, (user_msg, assistant_msg) in enumerate(hidden):
                _paint_turn(
                    user_msg=user_msg,
                    assistant_msg=assistant_msg,
                    newest=False,
                    turn_number=turn_idx + 1,
                    page=page,
                    show_booking=False,
                )
    last = len(turns) - 1
    offset = len(hidden)
    for turn_idx, (user_msg, assistant_msg) in enumerate(turns):
        _paint_turn(
            user_msg=user_msg,
            assistant_msg=assistant_msg,
            newest=turn_idx == last,
            turn_number=offset + turn_idx + 1,
            page=page,
            show_booking=assistant_count >= BOOKING_CTA_MIN_ANSWERS,
        )
    # Step 2: the done marker the browser script waits for.
    _paint_done_marker(ask_paint_id)


def _card_page() -> CardPage:
    indexed_stats = st.session_state.get(INDEXED_DOC_STATS) or {}
    return CardPage(
        page_count=int(indexed_stats.get("text_pages") or indexed_stats.get("pages") or 0),
        any_blank_pages=int(indexed_stats.get("blank_pages") or 0) > 0,
        pdf_bytes=st.session_state.get(UPLOADED_PDF_BYTES),
    )


def _paint_turn(
    *,
    user_msg: dict | None,
    assistant_msg: dict,
    newest: bool,
    turn_number: int,
    page: CardPage,
    show_booking: bool,
) -> None:
    question = (user_msg or {}).get("content") or assistant_msg.get("for_question") or ""
    card_key = _card_paint_key(assistant_msg, turn_number)
    # Step 1: earlier turns stay a one-line row until the visitor opens them.
    if newest:
        _paint_answer_card(
            question=question,
            assistant_msg=assistant_msg,
            newest=True,
            turn_number=turn_number,
            page=page,
            show_question=True,
        )
    else:
        label = collapsed_turn_label(
            question,
            assistant_msg.get("sources") or [],
            assistant_msg.get("content") or "",
        )
        with st.container(key=f"turn_{card_key}"):
            with st.expander(label, expanded=False):
                _paint_answer_card(
                    question=question,
                    assistant_msg=assistant_msg,
                    newest=False,
                    turn_number=turn_number,
                    page=page,
                    show_question=False,
                )
    if newest and show_booking:
        render_booking_cta(booking_url())
    if st.session_state[DEVELOPER_MODE] and assistant_msg.get("sources"):
        _paint_eval_panels(assistant_msg, turn_label=f"turn {turn_number}")


def _paint_answer_card(
    *,
    question: str,
    assistant_msg: dict,
    newest: bool,
    turn_number: int,
    page: CardPage,
    show_question: bool,
) -> None:
    """The open card: answer, quote, and the page badge from #338."""
    render_answer_card(
        question=question,
        answer=assistant_msg.get("content") or "",
        sources=assistant_msg.get("sources") or [],
        refusal=assistant_msg.get("refusal"),
        expanded=newest,
        timing=assistant_msg.get("timing"),
        developer_mode=st.session_state[DEVELOPER_MODE],
        page_count=page.page_count,
        any_blank_pages=page.any_blank_pages,
        pdf_bytes=page.pdf_bytes,
        card_key=_card_paint_key(assistant_msg, turn_number),
        show_question=show_question,
    )


def _card_paint_key(message: dict, fallback: int) -> str:
    """Card key that stays put when the history cap drops the oldest turn."""
    paint_id = message.get("paint_id")
    if paint_id:
        return str(paint_id)
    return str(fallback)


def _paint_eval_panels(assistant_msg: dict, *, turn_label: str) -> None:
    render_source_checklist(
        assistant_msg["sources"],
        target_section=assistant_msg.get("target_section"),
        title=dev_panel_title(
            "Source checklist (eval)",
            preview=assistant_msg.get("for_question"),
            fallback=turn_label,
        ),
    )
    if assistant_msg.get("eval_context"):
        render_eval_context_panel(
            assistant_msg["eval_context"],
            target_section=assistant_msg.get("target_section"),
            chunk_count=assistant_msg.get("eval_chunk_count"),
            title=dev_panel_title(
                "Exact context fed to LLM",
                preview=assistant_msg.get("for_question"),
                fallback=turn_label,
            ),
            top_k=load_demo_settings().retrieval_config.top_k,
        )


def _paint_done_marker(ask_paint_id: int) -> None:
    card_cap = MAX_CHAT_MESSAGES // 2
    st.markdown(
        (
            f'<div id="app-ask-done" data-ask-id="{ask_paint_id}" '
            f'data-ask-cap="{card_cap}" hidden aria-hidden="true"></div>'
        ),
        unsafe_allow_html=True,
    )


def keep_earlier_answers(slot) -> None:
    """Leave finished cards on screen while the next answer loads."""
    with slot.container():
        _fill_answer_cards()


def append_chat_message(
    role: str,
    content: str,
    *,
    sources: list[dict] | None = None,
    timing: dict[str, float] | None = None,
    for_question: str | None = None,
    eval_context: str | None = None,
    target_section: str | None = None,
    eval_chunk_count: int | None = None,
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
    if role == "assistant" and st.session_state[DEVELOPER_MODE]:
        if eval_context:
            message["eval_context"] = eval_context
        if target_section:
            message["target_section"] = target_section
        if eval_chunk_count is not None:
            message["eval_chunk_count"] = eval_chunk_count
    if role == "assistant":
        # Stable card id. The turn index repeats once history is at the cap.
        st.session_state[ASK_PAINT_ID] = int(st.session_state.get(ASK_PAINT_ID) or 0) + 1
        message["paint_id"] = st.session_state[ASK_PAINT_ID]
    st.session_state[MESSAGES].append(message)
    if len(st.session_state[MESSAGES]) > MAX_CHAT_MESSAGES:
        st.session_state[MESSAGES] = st.session_state[MESSAGES][-MAX_CHAT_MESSAGES:]


def render_generation_error_banner() -> None:
    """Developer banner that survives reruns (e.g. sidebar toggles) until dismissed."""
    if not st.session_state[DEVELOPER_MODE]:
        return
    err = st.session_state.get(LAST_GENERATION_ERROR)
    if not err:
        return
    reason = err.get("user_reason", "Generation failed.")
    st.error(reason)
    detail = err.get("detail")
    if detail:
        with st.expander("Technical details", expanded=False):
            st.code(detail, language="text")
    if st.button("Dismiss", key="dismiss_generation_error_banner"):
        st.session_state[LAST_GENERATION_ERROR] = None
        st.rerun()
