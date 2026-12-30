"""Phase D, answer: one ask attempt across Streamlit reruns.

Story: Ask can stop mid look-up with a BaseException that is not Exception.
Steps: key the attempt, start or resume it, and log a stop that left it open.
Downstream: the chat look-up starts or resumes the attempt, then stores the reply.
"""

from __future__ import annotations

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from question.queue import note_started
from setup.session_keys import ASK_INFLIGHT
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
