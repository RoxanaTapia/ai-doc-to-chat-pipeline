"""Question, handle the question: open the attempt, retrieve the chunks, then generate."""

from __future__ import annotations

import time
from dataclasses import replace

from ai_doc.retrieve import RetrieveSettings
from question.answer_once import start_or_resume_attempt
from question.generate import generate
from question.models import (
    LOOKUP_ERRORS,
    Generated,
    LookUp,
    LookUpClock,
    RetrievalFailed,
    Retrieved,
    elapsed_ms,
)
from question.retrieve import publish_retrieval, retrieve
from question.stage_log import log_ask_stage
from setup.dev_switches import hold_scripted_wait
from setup.settings import GenerateSettings

RETRIEVAL_FAILED_MODE = "retrieval_failed"
ANSWER_ERRORS = (RetrievalFailed, *LOOKUP_ERRORS)


def handle_question(
    question: str,
    *,
    retrieve_settings: RetrieveSettings,
    generate_settings: GenerateSettings,
) -> LookUp:
    """Handle one question: open the attempt, retrieve, then generate.

    Story: the waiting bubble is already painted. This call pauses for the
    smoke server, opens or resumes the attempt, finds the chunks, and writes
    the answer.
    Steps: open or resume the attempt, reuse or run the search, publish the
    chunks, then generate the answer.
    Downstream: save_answer_and_repaint turns the result into a chat card.
    Any failure comes back as an error card, never an exception.
    """
    # Step 1: open or resume the attempt (pause for the smoke server first).
    hold_scripted_wait()
    attempt = start_or_resume_attempt(question)
    started = time.perf_counter()
    clock = LookUpClock.start(started, timeout_s=generate_settings.timeout_seconds)
    retrieved: Retrieved | None = None
    try:
        # Step 2: reuse the search a rerun already finished, or run
        # retrieve within the time limit and save it.
        if not attempt.resuming:
            log_ask_stage("start", attempt=attempt.log_id)
        retrieved = retrieve(attempt, settings=retrieve_settings, clock=clock)
        # Step 3: log and publish the chunks for the page.
        retrieved = publish_retrieval(attempt.question, retrieved)
        # Step 4: generate the answer (usage cap and store guard stay in generate).
        generated = generate(
            attempt,
            retrieved=retrieved,
            context_guard=generate_settings.context_guard,
            clock=clock,
        )
    except ANSWER_ERRORS as error:
        # Any failure becomes the error card.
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
