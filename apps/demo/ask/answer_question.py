"""Ask, answer the question: retrieve the chunks, then generate the answer."""

from __future__ import annotations

from dataclasses import replace

from ask.generate import generate_answer
from ask.models import (
    LOOKUP_ERRORS,
    AskStart,
    Generated,
    LookUp,
    LookUpClock,
    RetrievalFailed,
    Retrieved,
    elapsed_ms,
)
from ask.retrieve import publish_retrieval, retrieve_chunks
from ask.stage_log import log_ask_stage
from setup.settings import DemoSettings

RETRIEVAL_FAILED_MODE = "retrieval_failed"
ANSWER_ERRORS = (RetrievalFailed, *LOOKUP_ERRORS)


def answer_question(attempt: AskStart, *, settings: DemoSettings, started: float) -> LookUp:
    """Answer one question: retrieve the chunks, then generate the answer.

    Story: the question becomes ranked chunks and a context, then an answer.
    Steps: retrieve the chunks, then generate the answer.
    Downstream: save_answer_and_repaint turns the result into a chat card.
    Any failure comes back as an error card, never an exception.
    """
    clock = LookUpClock.start(started, timeout_s=settings.ask.timeout_seconds)
    retrieved: Retrieved | None = None
    try:
        # Step 1: retrieve the chunks.
        retrieved = retrieve_chunks(attempt, settings=settings, clock=clock)
        # Step 2: generate the answer.
        generated = generate_answer(attempt, retrieved=retrieved, settings=settings, clock=clock)
    except ANSWER_ERRORS as error:
        return _failed_answer(
            attempt.question,
            retrieved=_retrieved_so_far(error, retrieved),
            error=_error_cause(error),
            clock=clock,
            started=started,
            attempt_id=attempt.log_id,
        )
    return LookUp(retrieved=retrieved, generated=generated, started=started)


def _retrieved_so_far(error: BaseException, retrieved: Retrieved | None) -> Retrieved:
    """Partial retrieval from RetrievalFailed, else what retrieve already returned."""
    if isinstance(error, RetrievalFailed):
        return error.partial
    return retrieved if retrieved is not None else Retrieved()


def _error_cause(error: BaseException) -> BaseException:
    """The underlying lookup error. RetrievalFailed wraps the cause."""
    if isinstance(error, RetrievalFailed):
        return error.cause
    return error


def _failed_answer(
    question: str,
    *,
    retrieved: Retrieved,
    error: BaseException,
    clock: LookUpClock,
    started: float,
    attempt_id: str = "",
) -> LookUp:
    """Turn a lookup error into an error answer. Log it and keep the diagnostics."""
    retrieval_ms = elapsed_ms(clock.retrieval_start)
    log_ask_stage(
        "error",
        attempt=attempt_id,
        elapsed_ms=retrieval_ms,
        reason=type(error).__name__,
    )
    failed = replace(
        retrieved,
        raw_results=[],
        mode=RETRIEVAL_FAILED_MODE,
        retrieval_ms=retrieval_ms,
        retrieved_docs=[],
        context="",
    )
    publish_retrieval(question, failed)
    return LookUp(
        retrieved=failed,
        generated=Generated(),
        retrieval_error=error,
        started=started,
    )
