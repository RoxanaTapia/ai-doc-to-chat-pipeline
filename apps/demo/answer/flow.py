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

from answer.attempt import begin_ask, interrupted_ask
from answer.busy_screen import open_busy_surface, run_busy, show_answering
from answer.cite import store_reply
from answer.dev_panels import show_look_up_details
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
    """Answer one queued question and rerun so the idle pass paints its card.

    Story: the visitor asked; earlier cards stay up while this one is found.
    Steps: start or resume the attempt, go busy, look it up, show developer
    panels, then store the reply.
    Downstream: every branch ends in ``st.rerun()``. ``doc_status`` stays
    ``answering`` until ``paint_idle_answers`` has painted the new card.
    """
    # Each step paints or writes session state; their order is the busy-line contract.
    with interrupted_ask(question):
        # Step 1: start this attempt, or resume one a rerun stopped.
        start = begin_ask(question)
        # Step 2: clear the chips, keep earlier cards, and go busy.
        show_answering(question, slots=slots)
        with st.container():
            # Step 3: the look-up, under the typing line.
            surface = open_busy_surface(question)
            look_up = run_busy(
                surface,
                lambda: _look_up(start, settings=settings, total_start=surface.started),
            )
            total_ms = elapsed_ms(surface.started)
            # Step 4: metrics, and the developer panels for this look-up.
            show_look_up_details(look_up, question=question, total_ms=total_ms, settings=settings)
        # Step 5: store the reply and rerun.
        store_reply(
            look_up,
            question=question,
            total_ms=total_ms,
            surface=surface,
            slots=slots,
            settings=settings,
        )


def _look_up(start: AskStart, *, settings: DemoSettings, total_start: float) -> LookUp:
    """Retrieve, then let the guard, the cap, or the model answer.

    Story: one question becomes ranked chunks, a context, and an answer.
    Steps: read the knobs, retrieve (or reuse a stashed retrieval), then
    decide guard, cap, or model.
    Downstream: ``store_reply`` turns the result into a chat message. A
    failure in any step comes back as a retrieval error, not an exception.
    """
    retrieval_start = time.perf_counter()
    retrieved = Retrieved()
    try:
        # Step 1: knobs for this look-up.
        inputs = retrieval_inputs(settings)
        timeout_seconds = settings.ask_timeout_seconds
        # Step 2: retrieve, or reuse what an interrupted pass already found.
        retrieved = retrieve_or_resume(
            start,
            inputs=inputs,
            settings=settings,
            retrieval_start=retrieval_start,
            total_start=total_start,
            timeout_seconds=timeout_seconds,
        )
        # Step 3: context guard, usage cap, then the model.
        generated = answer_from_context(
            start,
            retrieved=retrieved,
            settings=settings,
            dummy_mode=inputs.dummy_mode,
            total_start=total_start,
            timeout_seconds=timeout_seconds,
        )
    except RetrievalFailed as failed:
        return _failed_look_up(start.question, failed.partial, failed.cause, retrieval_start)
    except LOOKUP_ERRORS as exc:
        return _failed_look_up(start.question, retrieved, exc, retrieval_start)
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
