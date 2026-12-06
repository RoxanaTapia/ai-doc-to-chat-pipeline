"""Phase D, look-up: retrieve the chunks, then generate the answer."""

from __future__ import annotations

from dataclasses import replace

import streamlit as st

from answer.generate import generate_answer
from answer.retrieve import publish_retrieval, retrieve_chunks
from setup.session_keys import LAST_ANSWER
from setup.settings import DemoSettings
from shared.models import (
    LOOKUP_ERRORS,
    AskStart,
    Generated,
    LookUp,
    LookUpClock,
    RetrievalFailed,
    Retrieved,
    elapsed_ms,
)
from shared.runtime import log_ask_stage


def look_up(attempt: AskStart, *, settings: DemoSettings, total_start: float) -> LookUp:
    """RAG for one question: retrieve the chunks, then generate the answer.

    Story: the question becomes ranked chunks and a context, then an answer.
    Steps: 1 retrieve, 2 generate.
    Downstream: save_answer_and_repaint turns the result into a chat card.
    Any failure comes back as an error card, never an exception.
    """
    clock = LookUpClock.start(total_start, timeout_s=settings.ask_timeout_seconds)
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
            attempt.question, retrieved=failed.partial, error=failed.cause, clock=clock
        )
    except LOOKUP_ERRORS as error:
        return look_up_failed(attempt.question, retrieved=retrieved, error=error, clock=clock)
    return LookUp(retrieved=retrieved, generated=generated)


def look_up_failed(
    question: str,
    *,
    retrieved: Retrieved,
    error: BaseException,
    clock: LookUpClock,
) -> LookUp:
    """The one error handler for the look-up: log, clear the last retrieval, keep diagnostics."""
    retrieval_ms = elapsed_ms(clock.retrieval_start)
    log_ask_stage("error", question=question, elapsed_ms=retrieval_ms, reason=type(error).__name__)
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
    return LookUp(retrieved=failed, generated=Generated(), retrieval_error=error)
