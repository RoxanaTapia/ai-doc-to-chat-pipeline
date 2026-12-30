"""Tour, answer: the chat transcript, the capture storyboard, and the error banner."""

from __future__ import annotations

import streamlit as st

from ai_doc.rag.answer.checks import INSUFFICIENT_CONTEXT_ANSWER, is_insufficient_answer
from document.status import document_is_indexed
from setup.session import (
    ASK_PAINT_ID,
    DEVELOPER_MODE,
    LAST_GENERATION_ERROR,
    MESSAGES,
)
from setup.test_hooks import storyboard_requested
from tour.copy.page_copy import STARTER_CHIPS

from .answer_text import question_preview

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
