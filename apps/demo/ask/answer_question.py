"""Ask, answer the question: open the attempt, retrieve the chunks, then generate."""

from __future__ import annotations

import functools
import time
from collections.abc import Callable
from dataclasses import replace

import ai_doc.retrieve_chunks as engine_retrieve
from ai_doc.retrieval_settings import RetrievalSettings
from ask.answer_once import start_or_resume_attempt
from ask.generate import generate_answer
from ask.models import (
    LOOKUP_ERRORS,
    Generated,
    LookUp,
    LookUpClock,
    RetrievalFailed,
    Retrieved,
    SearchInputs,
    elapsed_ms,
)
from ask.retrieve import (
    cross_encoder,
    load_saved_search,
    publish_retrieval,
    read_search_inputs,
    save_search,
)
from ask.stage_log import log_ask_stage
from ask.timeout import AskTimeoutError, run_with_timeout
from setup.dev_switches import hold_scripted_wait
from setup.settings import DemoSettings

RETRIEVAL_FAILED_MODE = "retrieval_failed"
ANSWER_ERRORS = (RetrievalFailed, *LOOKUP_ERRORS)


def answer_question(question: str, *, settings: DemoSettings) -> LookUp:
    """Answer one question: open the attempt, retrieve, then generate.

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
    clock = LookUpClock.start(started, timeout_s=settings.ask.timeout_seconds)
    retrieved: Retrieved | None = None
    try:
        # Step 2: reuse the search a rerun already finished, or run
        # ai_doc.retrieve_chunks within the time limit and save it.
        if not attempt.resuming:
            log_ask_stage("start", attempt=attempt.log_id)
        saved = load_saved_search(attempt)
        if saved is not None:
            retrieved = saved
        else:
            retrieved = _search_within_time_limit(attempt.question, settings=settings, clock=clock)
            save_search(attempt, retrieved)
        # Step 3: log and publish the chunks for the page.
        retrieved = publish_retrieval(attempt.question, retrieved)
        # Step 4: generate the answer (usage cap and store guard stay in ask/generate).
        generated = generate_answer(attempt, retrieved=retrieved, settings=settings, clock=clock)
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


def _search_within_time_limit(
    question: str,
    *,
    settings: DemoSettings,
    clock: LookUpClock,
) -> Retrieved:
    """Run engine retrieve_chunks once under the ask time budget.

    Story: one question becomes ranked chunks and a context string.
    Steps: read the search inputs, prepare one engine retrieve, then run it
    within the ask time limit.
    Downstream: answer_question saves and publishes the result.
    """
    # Step 1: read the search inputs (indexes, strategy, reranker on or off).
    search = read_search_inputs(settings)
    # Step 2: prepare one engine retrieve_chunks call from the retrieval settings.
    retrieve_once = functools.partial(
        engine_retrieve.retrieve_chunks,
        question,
        indexes=search.indexes,
        settings=_retrieval_settings(search, settings),
        use_page_separators=search.use_page_separators,
        load_reranker=cross_encoder,
    )
    # Step 3: run it once within the ask time limit.
    return _within_time_limit(retrieve_once, clock)


def _retrieval_settings(search: SearchInputs, settings: DemoSettings) -> RetrievalSettings:
    """Pack the demo search knobs into the engine retrieval settings."""
    return RetrievalSettings(
        config=settings.search.retrieval_config,
        strategy=search.strategy,
        reranker_enabled=search.enable_reranker,
        reranker_model_name=settings.search.reranker_model_name,
        hard_context_filter=settings.search.hard_context_filter,
        context_min_chunks=settings.search.context_min_chunks,
        context_sufficiency_guard=settings.search.context_guard,
    )


def _within_time_limit(call: Callable[[], Retrieved], clock: LookUpClock) -> Retrieved:
    """Run one retrieve call inside the ask time budget, or raise RetrievalFailed."""
    try:
        return run_with_timeout(call, clock.seconds_left())
    except AskTimeoutError as error:
        raise RetrievalFailed(error, partial=Retrieved()) from error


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
