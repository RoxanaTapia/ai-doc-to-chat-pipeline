"""Tour, chat: save the look-up as an assistant turn, then rerun.

Every path ends in ``st.rerun()`` so the idle pass paints the new card.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from ai_doc.generate.checks import visitor_refusal_answer
from document.status import paint_status
from question.answer_once import finish_ask
from question.errors import generation_failure_reason
from question.models import LookUp, PageSlots
from question.timeout import AskTimeoutError
from setup.session import LAST_GENERATION_ERROR
from setup.settings import DemoSettings
from tour.answer_card.answer_text import build_sources_payload
from tour.answer_card.cards import append_chat_message
from tour.copy.sentences import CLIENT_COPY

if TYPE_CHECKING:
    from tour.answer_card.timing import TypingLine


@dataclass(frozen=True)
class Reply:
    """The assistant message a successful look-up stores."""

    message: str
    sources: list[dict]
    timing: dict[str, float] | None


def save_answer_and_repaint(
    look_up: LookUp,
    *,
    question: str,
    total_ms: float,
    typing: TypingLine,
    slots: PageSlots,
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
            message=CLIENT_COPY["retrieval_failed"],
            status_text=CLIENT_COPY["retrieval_failed"],
            timing=timing,
            typing=typing,
            slots=slots,
        )
    elif generation_error is not None:
        reason = _record_generation_error(generation_error)
        _store_failure(
            question,
            message=f"{CLIENT_COPY['generation_failed']} {reason}",
            status_text=reason,
            timing=timing,
            typing=typing,
            slots=slots,
        )
    else:
        _store_answer(look_up, question=question, timing=timing, typing=typing, settings=settings)


def _reply_timing(look_up: LookUp, *, total_ms: float) -> dict[str, float] | None:
    """The timing a stored reply carries, or None when nothing was measured."""
    timing_payload = {
        "total_ms": total_ms,
        "retrieval_ms": look_up.retrieved.retrieval_ms,
        "generation_ms": look_up.generated.generation_ms,
    }
    return timing_payload if total_ms > 0 else None


def _rerun_after_answer() -> None:
    """Repaint the pane that asked. A full run still reruns the whole page."""
    ctx = get_script_run_ctx()
    if ctx is not None and ctx.fragment_ids_this_run:
        st.rerun(scope="fragment")
    st.rerun()


def _store_failure(
    question: str,
    *,
    message: str,
    status_text: str,
    timing: dict[str, float] | None,
    typing: TypingLine,
    slots: PageSlots,
) -> None:
    """Store a failed look-up as an assistant turn, show the error line, and rerun."""
    append_chat_message(
        "assistant",
        message,
        timing=timing,
        for_question=question,
    )
    finish_ask(question)
    typing.typing_slot.empty()
    typing.timer_placeholder.empty()
    paint_status(slots.status, "error", status_text)
    _rerun_after_answer()


def _record_generation_error(exc: BaseException) -> str:
    """Keep the short reason for the banner; the raw text stays in ``detail``."""
    if isinstance(exc, AskTimeoutError):
        reason = CLIENT_COPY["doc_timeout"]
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
    typing: TypingLine,
    settings: DemoSettings,
) -> None:
    """Store the answer (or the cap text) and rerun so the idle pass paints its card."""
    reply = _reply_for(look_up, question=question, timing=timing, settings=settings)
    append_chat_message(
        "assistant",
        reply.message,
        sources=reply.sources,
        timing=reply.timing,
        for_question=question,
    )
    finish_ask(question)
    typing.typing_slot.empty()
    typing.timer_placeholder.empty()
    # Keep doc_status "answering" across this rerun. Painting "ready" here
    # cleared the busy line before the idle run could paint the new card.
    _rerun_after_answer()


def _reply_for(
    look_up: LookUp,
    *,
    question: str,
    timing: dict[str, float] | None,
    settings: DemoSettings,
) -> Reply:
    if look_up.generated.usage_blocked:
        return Reply(
            message=look_up.generated.answer or CLIENT_COPY["usage_cap"],
            sources=[],
            timing=None,
        )
    message = visitor_refusal_answer(look_up.generated.answer or CLIENT_COPY["no_answer"], question)
    sources = build_sources_payload(
        look_up.retrieved.retrieved_docs,
        query=question,
        answer=message,
        display_max=settings.sources.display_max,
        preview_chars=settings.sources.preview_chars,
    )
    return Reply(
        message=message,
        sources=sources,
        timing=timing,
    )
