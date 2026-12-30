"""Ask, look-up: retrieve the chunks, then generate the answer."""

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


def look_up(attempt: AskStart, *, settings: DemoSettings, total_start: float) -> LookUp:
    """RAG for one question: retrieve the chunks, then generate the answer.

    Story: the question becomes ranked chunks and a context, then an answer.
    Steps: 1 retrieve, 2 generate.
    Downstream: save_answer_and_repaint turns the result into a chat card.
    Any failure comes back as an error card, never an exception.
    """
    clock = LookUpClock.start(total_start, timeout_s=settings.ask.timeout_seconds)
    retrieved = Retrieved()  # what the error card can still show
    try:
        # Step 1: retrieve. Find the chunks that answer the question,
        # or reuse the search a rerun already finished.
        retrieved = retrieve_chunks(attempt, settings=settings, clock=clock)
        # Step 2: generate. Write the answer from those chunks
        # (context guard, usage cap, then the model).
        generated = generate_answer(attempt, retrieved=retrieved, settings=settings, clock=clock)
    except RetrievalFailed as failed:
        return look_up_failed(
            attempt.question,
            retrieved=failed.partial,
            error=failed.cause,
            clock=clock,
            attempt_id=attempt.log_id,
        )
    except LOOKUP_ERRORS as error:
        return look_up_failed(
            attempt.question,
            retrieved=retrieved,
            error=error,
            clock=clock,
            attempt_id=attempt.log_id,
        )
    return LookUp(retrieved=retrieved, generated=generated)


def look_up_failed(
    question: str,
    *,
    retrieved: Retrieved,
    error: BaseException,
    clock: LookUpClock,
    attempt_id: str = "",
) -> LookUp:
    """The one error handler for the look-up: log, clear the last retrieval, keep diagnostics."""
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
    return LookUp(retrieved=failed, generated=Generated(), retrieval_error=error)
