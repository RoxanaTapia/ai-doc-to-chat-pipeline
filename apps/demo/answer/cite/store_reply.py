"""Phase D, cite: store the look-up as an assistant turn, then rerun.

Every path ends in ``st.rerun()`` so the idle pass paints the new card.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from ai_doc.rag.citations import visitor_refusal_answer
from ai_doc.rag.question import extract_target_section
from answer.generate import generation_failure_reason
from document.status import paint_status
from question.form import finish_ask
from setup.session_keys import DEVELOPER_MODE, LAST_ANSWER, LAST_GENERATION_ERROR
from setup.settings import DemoSettings
from shared.models import LookUp
from shared.page_copy import _CLIENT_COPY
from shared.runtime import AskTimeoutError

from .answer_text import _build_sources_payload
from .cards import _append_chat_message
from .timing import _remember_response_timing

if TYPE_CHECKING:
    from answer.busy_screen import BusySurface

RETRIEVAL_FAILED_REPLY = "I couldn't retrieve relevant document chunks right now. Please try again."
NO_ANSWER_FALLBACK = "I could not generate an answer at this time. Please try again."
GENERATION_FAILED_PREFIX = "I couldn't generate an answer right now."


@dataclass(frozen=True)
class Reply:
    """The assistant message a successful look-up stores."""

    message: str
    sources: list[dict]
    timing: dict[str, float] | None
    target_section: str | None
    eval_context: str | None


def store_reply(
    look_up: LookUp,
    *,
    question: str,
    total_ms: float,
    surface: BusySurface,
    status_slot: DeltaGenerator,
    settings: DemoSettings,
) -> None:
    """Route the look-up to the failure or answer store. Both end in ``st.rerun()``."""
    timing = _reply_timing(look_up, total_ms=total_ms)
    retrieval_error = look_up.retrieval_error
    generation_error = look_up.generated.error
    if isinstance(retrieval_error, AskTimeoutError):
        generation_error = retrieval_error
        retrieval_error = None
    if retrieval_error is not None:
        _store_failure(
            question,
            message=RETRIEVAL_FAILED_REPLY,
            status_text=RETRIEVAL_FAILED_REPLY,
            timing=timing,
            surface=surface,
            status_slot=status_slot,
        )
    elif generation_error is not None:
        reason = _record_generation_error(generation_error)
        _store_failure(
            question,
            message=f"{GENERATION_FAILED_PREFIX} {reason}",
            status_text=reason,
            timing=timing,
            surface=surface,
            status_slot=status_slot,
        )
    else:
        _store_answer(look_up, question=question, timing=timing, surface=surface, settings=settings)


def _reply_timing(look_up: LookUp, *, total_ms: float) -> dict[str, float] | None:
    """The timing a stored reply carries, or None when nothing was measured."""
    timing_payload = {
        "total_ms": total_ms,
        "retrieval_ms": look_up.retrieved.retrieval_ms,
        "generation_ms": look_up.generated.generation_ms,
    }
    return timing_payload if total_ms > 0 else None


def _store_failure(
    question: str,
    *,
    message: str,
    status_text: str,
    timing: dict[str, float] | None,
    surface: BusySurface,
    status_slot: DeltaGenerator,
) -> None:
    """Store a failed look-up as an assistant turn, show the error line, and rerun."""
    _remember_response_timing(timing)
    _append_chat_message(
        "assistant",
        message,
        timing=timing,
        for_question=question,
    )
    finish_ask(question)
    surface.typing_slot.empty()
    surface.timer_placeholder.empty()
    paint_status(status_slot, "error", status_text)
    st.rerun()


def _record_generation_error(exc: BaseException) -> str:
    """Keep the short reason for the banner; the raw text stays in ``detail``."""
    st.session_state[LAST_ANSWER] = None
    if isinstance(exc, AskTimeoutError):
        reason = _CLIENT_COPY["doc_timeout"]
    else:
        reason, _ = generation_failure_reason(exc)
    st.session_state[LAST_GENERATION_ERROR] = {
        "user_reason": reason,
        "detail": str(exc),
    }
    return reason


def _store_answer(
    look_up: LookUp,
    *,
    question: str,
    timing: dict[str, float] | None,
    surface: BusySurface,
    settings: DemoSettings,
) -> None:
    """Store the answer (or the cap text) and rerun so the idle pass paints its card."""
    usage_blocked = look_up.generated.usage_blocked
    raw_results = look_up.retrieved.raw_results
    reply = _reply_for(look_up, question=question, timing=timing, settings=settings)
    _remember_response_timing(reply.timing)
    _append_chat_message(
        "assistant",
        reply.message,
        sources=reply.sources,
        timing=reply.timing,
        for_question=question,
        eval_context=reply.eval_context,
        target_section=reply.target_section,
        eval_chunk_count=None if usage_blocked else len(raw_results),
    )
    finish_ask(question)
    surface.typing_slot.empty()
    surface.timer_placeholder.empty()
    # Keep doc_status "answering" across this rerun. Painting "ready" here
    # cleared the busy line before the idle run could paint the new card.
    st.rerun()


def _reply_for(
    look_up: LookUp,
    *,
    question: str,
    timing: dict[str, float] | None,
    settings: DemoSettings,
) -> Reply:
    if look_up.generated.usage_blocked:
        return Reply(
            message=_CLIENT_COPY["usage_cap"],
            sources=[],
            timing=None,
            target_section=None,
            eval_context=None,
        )
    message = visitor_refusal_answer(look_up.generated.answer or NO_ANSWER_FALLBACK, question)
    target_section = extract_target_section(question)
    sources = _build_sources_payload(
        look_up.retrieved.retrieved_docs,
        query=question,
        answer=message,
        display_max=settings.sources_display_max,
        preview_chars=settings.source_preview_chars,
    )
    return Reply(
        message=message,
        sources=sources,
        timing=timing,
        target_section=target_section,
        eval_context=look_up.retrieved.context if st.session_state[DEVELOPER_MODE] else None,
    )
