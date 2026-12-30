"""Ask, question: queue one Send, start or resume the attempt, finish when the reply is stored.

A second call with the same text is ignored while that text is still pending,
or within a short window of the look-up. Ask can stop mid look-up with a
BaseException that is not Exception; the next pass resumes that attempt once.
"""

from __future__ import annotations

import time
from collections.abc import MutableMapping
from typing import Any

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from ask.answer_once import current_generation, drop_answer, open_generation
from ask.models import AskKey, AskStart
from ask.stage_log import log_ask_stage
from setup.session_keys import ASK_INFLIGHT, CLEAR_ASK_BOX, LAST_QUEUED_QUESTION, QUEUED_QUESTION

REPEAT_ASK_WINDOW_S = 2.0
# Accepts st.session_state and a plain dict in tests. Streamlit keys are str | int.
SessionState = MutableMapping[Any, Any]


def queue_question(
    state: SessionState,
    text: str,
    *,
    now: float | None = None,
) -> bool:
    """Queue stripped text once. False when it is empty or a duplicate.

    Does not mark the look-up in flight. That happens when a script pass
    actually starts it, so the pass that queued the text is not treated as a
    resume of a run that never began.
    """
    question = (text or "").strip()
    if not question:
        return False
    moment = time.monotonic() if now is None else now
    if duplicate_question(state, question, now=moment):
        state[CLEAR_ASK_BOX] = True
        return False
    state[QUEUED_QUESTION] = question
    state[LAST_QUEUED_QUESTION] = (question, moment)
    state[CLEAR_ASK_BOX] = True
    return True


def duplicate_question(state: SessionState, question: str, *, now: float) -> bool:
    """True when this text is already pending or was queued moments ago."""
    if (state.get(QUEUED_QUESTION) or "").strip() == question:
        return True
    if (state.get(ASK_INFLIGHT) or "").strip() == question:
        return True
    recent = _recent(state)
    if recent is None:
        return False
    text, at = recent
    return text == question and (now - at) < REPEAT_ASK_WINDOW_S


def _recent(state: SessionState) -> tuple[str, float] | None:
    raw = state.get(LAST_QUEUED_QUESTION)
    if not isinstance(raw, tuple) or len(raw) != 2:
        return None
    text, at = raw
    if not isinstance(text, str):
        return None
    try:
        return text, float(at)
    except (TypeError, ValueError):
        return None


def note_started(state: SessionState, question: str) -> None:
    """This pass is running the look-up. A later pass can see that it was abandoned."""
    state[ASK_INFLIGHT] = (question or "").strip()


def reply_is_stored(messages: Any, question: str) -> bool:
    """True when the latest user turn of this exact text already has a reply.

    An older completed ask of the same text does not count. A new ask is the
    user message that still has no assistant after it.
    """
    text = (question or "").strip()
    start = _latest_user_index(messages, text)
    if start is None or not isinstance(messages, list):
        return False
    return any(
        isinstance(message, dict) and message.get("role") == "assistant"
        for message in messages[start + 1 :]
    )


def user_turn_open(messages: Any, question: str) -> bool:
    """True when this text is the latest user turn and the reply is not stored yet."""
    text = (question or "").strip()
    if _latest_user_index(messages, text) is None:
        return False
    return not reply_is_stored(messages, text)


def _latest_user_index(messages: Any, question: str) -> int | None:
    if not isinstance(messages, list):
        return None
    found: int | None = None
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        if (message.get("content") or "") == question:
            found = index
    return found


def finish_question(
    state: SessionState,
    question: str,
    *,
    now: float | None = None,
) -> None:
    """The reply is stored. Drop the queue and keep a short duplicate window."""
    text = (question or "").strip()
    state[ASK_INFLIGHT] = ""
    if (state.get(QUEUED_QUESTION) or "").strip() == text:
        state.pop(QUEUED_QUESTION, None)
    if not text:
        return
    moment = time.monotonic() if now is None else now
    state[LAST_QUEUED_QUESTION] = (text, moment)


def start_or_resume_attempt(question: str) -> AskStart:
    """Open a new attempt, or pick up the one a rerun stopped mid look-up.

    Story: Ask can stop mid look-up with a BaseException that is not Exception.
    Steps: key the attempt, start or resume it, and log a stop that left it open.
    Downstream: the chat look-up starts or resumes the attempt, then stores the reply.
    """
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


def finish_ask(question: str) -> None:
    """The reply is stored. A late second Enter or Ask of this text stays quiet."""
    ctx = get_script_run_ctx()
    session_id = str(getattr(ctx, "session_id", "") or "")
    drop_answer((session_id, (question or "").strip()))
    finish_question(st.session_state, question)
