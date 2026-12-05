"""Phase D, answer: the stages in order, from the queued question to the stored reply.

Retrieve, context guard, usage cap, generate, then store and rerun. Each step
takes its inputs as arguments and returns a frozen result. Session writes stay
where the old inline path made them: a write is a yield point for a pending
Ask rerun, so its place relative to the stash and the logs matters.
"""

from __future__ import annotations

import time
from dataclasses import replace

import streamlit as st

from answer.attempt import log_if_rerun_stops, start_or_resume_attempt
from answer.busy_screen import (
    TypingLine,
    answer_area,
    run_busy,
    show_page_as_answering,
    show_question_with_typing_dots,
)
from answer.cite import save_answer_and_repaint
from answer.dev_panels import show_developer_panels
from answer.generate import answer_from_context
from answer.retrieve_step import publish_retrieval, retrieval_inputs, retrieve_or_resume
from document.status import chat_blocked_user_message, paint_status
from setup.session_keys import LAST_ANSWER
from setup.settings import DemoSettings
from shared.models import (
    LOOKUP_ERRORS,
    AskStart,
    Generated,
    LookUp,
    PageSlots,
    RetrievalFailed,
    Retrieved,
    elapsed_ms,
)
from shared.runtime import log_ask_stage

EMPTY_QUESTION_REPLY = "Please enter a non-empty question."


def answer_question(
    *,
    query: str | None,
    chat_ready: bool,
    uploaded_file,
    settings: DemoSettings,
    slots: PageSlots,
) -> None:
    """Run the queued question, or say why it cannot run yet."""
    if query and query.strip() and chat_ready:
        run_ask(query.strip(), settings=settings, slots=slots)
        return
    if query is not None and not chat_ready:
        paint_status(slots.status, "empty", chat_blocked_user_message(uploaded_file))
        return
    if query is not None:
        paint_status(slots.status, "error", EMPTY_QUESTION_REPLY)


def run_ask(
    question: str,
    *,
    settings: DemoSettings,
    slots: PageSlots,
) -> None:
    """Answer one question: busy screen, look-up, developer panels, saved card.

    Story: the visitor asked; earlier cards stay up while this one is found.
    Steps: start or resume the attempt, go busy, look it up, show developer
    panels, then save the reply.
    Downstream: every branch ends in ``st.rerun()``. ``doc_status`` stays
    ``answering`` until ``paint_idle_answers`` has painted the new card.
    """
    # Each step paints or writes session state; their order is the busy-line contract.
    with log_if_rerun_stops(question):
        # Step 1: a new attempt, or the one a rerun cut off.
        attempt = start_or_resume_attempt(question)
        # Step 2: hide the chips, keep earlier cards, show "answering".
        show_page_as_answering(question, slots=slots)
        with answer_area():
            # Step 3: echo the question with typing dots, and look it up meanwhile.
            typing = show_question_with_typing_dots(question)
            look_up = look_up_while_typing(typing, attempt=attempt, settings=settings)
            # Freeze wall time here, before developer panels, same moment as before.
            total_ms = typing.elapsed_ms()
            # Step 4: timings and chunks, developers only.
            show_developer_panels(look_up, question=question, total_ms=total_ms, settings=settings)
        # Step 5: save the answer card and repaint the page.
        save_answer_and_repaint(
            look_up,
            question=question,
            total_ms=total_ms,
            typing=typing,
            slots=slots,
            settings=settings,
        )


def look_up_while_typing(
    typing: TypingLine,
    *,
    attempt: AskStart,
    settings: DemoSettings,
) -> LookUp:
    """Run the look-up under the typing line; clear it only when the look-up raised."""
    return run_busy(
        typing,
        lambda: _look_up(attempt, settings=settings, total_start=typing.started),
    )


def _look_up(attempt: AskStart, *, settings: DemoSettings, total_start: float) -> LookUp:
    """Retrieve, then let the guard, the cap, or the model answer.

    Story: one question becomes ranked chunks, a context, and an answer.
    Steps: read the knobs, retrieve (or reuse a stashed retrieval), then
    decide guard, cap, or model.
    Downstream: ``save_answer_and_repaint`` turns the result into a chat message.
    A failure in any step comes back as a retrieval error, not an exception.
    """
    retrieval_start = time.perf_counter()
    retrieved = Retrieved()
    try:
        # Step 1: knobs for this look-up.
        inputs = retrieval_inputs(settings)
        timeout_seconds = settings.ask_timeout_seconds
        # Step 2: retrieve, or reuse what an interrupted pass already found.
        retrieved = retrieve_or_resume(
            attempt,
            inputs=inputs,
            settings=settings,
            retrieval_start=retrieval_start,
            total_start=total_start,
            timeout_seconds=timeout_seconds,
        )
        # Step 3: context guard, usage cap, then the model.
        generated = answer_from_context(
            attempt,
            retrieved=retrieved,
            settings=settings,
            dummy_mode=inputs.dummy_mode,
            total_start=total_start,
            timeout_seconds=timeout_seconds,
        )
    except RetrievalFailed as failed:
        return _failed_look_up(attempt.question, failed.partial, failed.cause, retrieval_start)
    except LOOKUP_ERRORS as exc:
        return _failed_look_up(attempt.question, retrieved, exc, retrieval_start)
    return LookUp(retrieved=retrieved, generated=generated)


def _failed_look_up(
    question: str,
    retrieved: Retrieved,
    exc: BaseException,
    retrieval_start: float,
) -> LookUp:
    """The one error handler for the look-up: log, clear the last retrieval, keep diagnostics."""
    retrieval_ms = elapsed_ms(retrieval_start)
    log_ask_stage("error", question=question, elapsed_ms=retrieval_ms, reason=type(exc).__name__)
    failed = replace(
        retrieved,
        raw_results=[],
        mode="retrieval_failed",
        retrieval_ms=retrieval_ms,
        retrieved_docs=[],
        context="",
    )
    publish_retrieval(question, failed)
    st.session_state[LAST_ANSWER] = None
    return LookUp(retrieved=failed, generated=Generated(), retrieval_error=exc)
