"""Phase D, answer: run one look-up, from the queued question to the stored reply.

Retrieve, context guard, usage cap, generate, then store and rerun. Each step
takes its inputs as arguments and returns a frozen result. Session writes stay
where the old inline path made them: a write is a yield point for a pending
Ask rerun, so its place relative to the stash and the logs matters.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace

import streamlit as st
import yaml
from streamlit.delta_generator import DeltaGenerator
from streamlit.runtime.scriptrunner import get_script_run_ctx
from streamlit.runtime.scriptrunner_utils.exceptions import RerunException, StopException

from ai_doc.rag import load_generation_config
from answer.busy_screen import _open_busy_surface, _run_busy, _show_answering
from answer.dev_panels import _show_look_up_details
from answer.generate_step import answer_from_context
from answer.retrieve_step import publish_retrieval, retrieval_inputs, retrieve_or_resume
from answer.store_reply import _store_reply
from document.status import _chat_blocked_user_message, paint_status
from question.queue import note_started
from setup.session_keys import ASK_INFLIGHT, DUMMY_GENERATOR_ONLY, LAST_ANSWER, QUEUED_QUESTION
from setup.settings import DemoSettings
from shared.models import (
    LOOKUP_ERRORS,
    AskKey,
    AskStart,
    Generated,
    LookUp,
    RetrievalFailed,
    Retrieved,
    elapsed_ms,
)
from shared.runtime import current_generation, log_ask_stage, open_generation

DEFAULT_ASK_TIMEOUT_S = 90.0
MIN_ASK_TIMEOUT_S = 1.0
EMPTY_QUESTION_REPLY = "Please enter a non-empty question."


def answer_question(
    *,
    query: str | None,
    chat_ready: bool,
    uploaded_file,
    settings: DemoSettings,
    status_slot: DeltaGenerator,
    chip_slot: DeltaGenerator,
    answers_slot: DeltaGenerator,
) -> None:
    """Run the queued question, or say why it cannot run yet."""
    if query and query.strip() and chat_ready:
        run_ask(
            query.strip(),
            settings=settings,
            status_slot=status_slot,
            chip_slot=chip_slot,
            answers_slot=answers_slot,
        )
    elif query is not None and not chat_ready:
        paint_status(status_slot, "empty", _chat_blocked_user_message(uploaded_file))
    elif query is not None:
        paint_status(status_slot, "error", EMPTY_QUESTION_REPLY)


def run_ask(
    question: str,
    *,
    settings: DemoSettings,
    status_slot: DeltaGenerator,
    chip_slot: DeltaGenerator,
    answers_slot: DeltaGenerator,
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
        _show_answering(
            question,
            chip_slot=chip_slot,
            answers_slot=answers_slot,
            status_slot=status_slot,
        )
        with st.container():
            # Step 3: the look-up, under the typing line.
            surface = _open_busy_surface(question)
            look_up = _run_busy(
                surface,
                lambda: _look_up(start, settings=settings, total_start=surface.started),
            )
            total_ms = elapsed_ms(surface.started)
            # Step 4: metrics, and the developer panels for this look-up.
            _show_look_up_details(look_up, question=question, total_ms=total_ms, settings=settings)
        # Step 5: store the reply and rerun.
        _store_reply(
            look_up,
            question=question,
            total_ms=total_ms,
            surface=surface,
            status_slot=status_slot,
            settings=settings,
        )


@contextmanager
def interrupted_ask(question: str) -> Iterator[None]:
    """Log a Streamlit stop that is not an Exception, then let the rerun proceed.

    ``RerunException`` and ``StopException`` inherit from BaseException, so the
    look-up's ``except Exception`` handlers never see them and nothing is logged.
    ``st.rerun()`` after the reply is stored raises too; that pass is the paint,
    and the question is no longer in flight.
    """
    try:
        yield
    except (RerunException, StopException) as exc:
        inflight = (st.session_state.get(ASK_INFLIGHT) or "").strip()
        queued = (st.session_state.get(QUEUED_QUESTION) or "").strip()
        if question and (inflight == question or queued == question):
            log_ask_stage("interrupted", question=question, reason=type(exc).__name__)
        raise


def begin_ask(question: str) -> AskStart:
    """Open a new attempt, or pick up the one a rerun stopped mid look-up."""
    ask_key = _ask_key(question)
    resuming = (st.session_state.get(ASK_INFLIGHT) or "").strip() == question
    if resuming:
        # The previous pass was stopped mid look-up (Ask's rerun). Finish it
        # once. Do not treat that pass's in-flight mark as a second question.
        log_ask_stage("abandoned", question=question, reason="unfinished")
        generation = current_generation(ask_key)
        if generation is None:
            generation = open_generation(ask_key)
    else:
        note_started(st.session_state, question)
        generation = open_generation(ask_key)
    return AskStart(question=question, ask_key=ask_key, generation=generation, resuming=resuming)


def _ask_key(question: str) -> AskKey:
    """Stash key for this browser session and question."""
    ctx = get_script_run_ctx()
    session_id = str(getattr(ctx, "session_id", "") or "")
    return session_id, (question or "").strip()


def _look_up(start: AskStart, *, settings: DemoSettings, total_start: float) -> LookUp:
    """Retrieve, then let the guard, the cap, or the model answer.

    Story: one question becomes ranked chunks, a context, and an answer.
    Steps: read the knobs, retrieve (or reuse a stashed retrieval), then
    decide guard, cap, or model.
    Downstream: ``_store_reply`` turns the result into a chat message. A
    failure in any step comes back as a retrieval error, not an exception.
    """
    retrieval_start = time.perf_counter()
    retrieved = Retrieved()
    try:
        # Step 1: knobs for this look-up.
        inputs = retrieval_inputs(settings)
        dummy_mode = st.session_state[DUMMY_GENERATOR_ONLY]
        timeout_seconds = _ask_timeout_seconds()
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
            dummy_mode=dummy_mode,
            total_start=total_start,
            timeout_seconds=timeout_seconds,
        )
    except RetrievalFailed as failed:
        return _failed_look_up(start.question, failed.partial, failed.cause, retrieval_start)
    except LOOKUP_ERRORS as exc:
        return _failed_look_up(start.question, retrieved, exc, retrieval_start)
    return LookUp(retrieved=retrieved, generated=generated)


def _ask_timeout_seconds() -> float:
    """Wall-clock cap for one look-up; matches generation.timeout_seconds."""
    try:
        configured = load_generation_config().get("timeout_seconds", DEFAULT_ASK_TIMEOUT_S)
        return max(MIN_ASK_TIMEOUT_S, float(configured))
    except (FileNotFoundError, OSError, yaml.YAMLError, TypeError, ValueError, KeyError):
        return DEFAULT_ASK_TIMEOUT_S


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
