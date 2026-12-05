"""Phase D, answer: one ask attempt across Streamlit reruns.

Story: Ask can stop mid look-up with a BaseException that is not Exception.
Steps: key the attempt, start or resume it, and log a stop that left it open.
Downstream: flow.run_ask wraps the busy path in log_if_rerun_stops so a stop is
logged once and the queued question stays put for the next pass.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx
from streamlit.runtime.scriptrunner_utils.exceptions import RerunException, StopException

from question.queue import note_started
from setup.session_keys import ASK_INFLIGHT, QUEUED_QUESTION
from shared.models import AskKey, AskStart
from shared.runtime import current_generation, log_ask_stage, open_generation


def start_or_resume_attempt(question: str) -> AskStart:
    """Open a new attempt, or pick up the one a rerun stopped mid look-up."""
    ask_key = ask_key_for(question)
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


def ask_key_for(question: str) -> AskKey:
    """Stash key for this browser session and question."""
    ctx = get_script_run_ctx()
    session_id = str(getattr(ctx, "session_id", "") or "")
    return session_id, (question or "").strip()


@contextmanager
def log_if_rerun_stops(question: str) -> Iterator[None]:
    """Log a Streamlit stop that is not an Exception, then let the rerun proceed.

    Story: ``RerunException`` and ``StopException`` inherit from BaseException,
    so the look-up's ``except Exception`` handlers never see them and nothing is
    logged unless this wrapper catches them.
    Steps: run the body; on a stop, log only while the question is still in
    flight or queued.
    Downstream: ``st.rerun()`` after the reply is stored raises too; that pass
    is the paint, and the question is no longer in flight, so it is not logged.
    """
    try:
        yield
    except (RerunException, StopException) as exc:
        inflight = (st.session_state.get(ASK_INFLIGHT) or "").strip()
        queued = (st.session_state.get(QUEUED_QUESTION) or "").strip()
        if question and (inflight == question or queued == question):
            log_ask_stage("interrupted", question=question, reason=type(exc).__name__)
        raise
