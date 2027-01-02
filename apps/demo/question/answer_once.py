"""Question, answer once: one model call per question across Streamlit reruns.

Story: Send queues one question. A rerun resumes that look-up. The reply is stored once.
Steps: queue, start or resume, call the model once, finish.
Downstream: handle_question stays the entry. The chat queues, answers, then stores the reply.
"""

from __future__ import annotations

import secrets
import threading
import time
from collections.abc import Callable, MutableMapping
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from typing import Any

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from question.models import AskKey, AskStart
from question.stage_log import hashed_attempt_id, log_ask_stage
from question.timeout import AskTimeoutError
from setup.session import ASK_INFLIGHT, CLEAR_ASK_BOX, LAST_QUEUED_QUESTION, QUEUED_QUESTION

REPEAT_ASK_WINDOW_S = 2.0
SessionState = MutableMapping[Any, Any]

_CALL_LOCK = threading.Lock()
_GENERATION: dict[AskKey, int] = {}
_STASH: dict[AskKey, tuple[int, str]] = {}
_PENDING: dict[AskKey, tuple[int, Future[Any]]] = {}
_POOLS: dict[AskKey, ThreadPoolExecutor] = {}
_CLAIMED: dict[AskKey, set[tuple[int | None, str]]] = {}
_LOG_IDS: dict[AskKey, tuple[int, str]] = {}


def reset_call_state() -> None:
    """Drop stashed answers and pending calls. Tests use this between cases."""
    with _CALL_LOCK:
        pools = list(_POOLS.values())
        _GENERATION.clear()
        _STASH.clear()
        _PENDING.clear()
        _POOLS.clear()
        _CLAIMED.clear()
        _LOG_IDS.clear()
    for pool in pools:
        pool.shutdown(wait=False, cancel_futures=False)


def _release_pool(key: AskKey) -> None:
    pool = _POOLS.pop(key, None)
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=False)


def _new_log_id() -> str:
    """Hashed id for one attempt. The random source is not the question."""
    return hashed_attempt_id(secrets.token_hex(16))


def _bump_generation(key: AskKey) -> int:
    generation = _GENERATION.get(key, 0) + 1
    _GENERATION[key] = generation
    _STASH.pop(key, None)
    _PENDING.pop(key, None)
    _CLAIMED.pop(key, None)
    _LOG_IDS[key] = (generation, _new_log_id())
    _release_pool(key)
    return generation


def attempt_log_id(key: AskKey) -> str:
    """Hashed log id for the current generation of this attempt."""
    with _CALL_LOCK:
        generation = _GENERATION.get(key)
        item = _LOG_IDS.get(key)
        if item is not None and generation is not None and item[0] == generation:
            return item[1]
        log_id = _new_log_id()
        if generation is not None:
            _LOG_IDS[key] = (generation, log_id)
        return log_id


def open_generation(key: AskKey) -> int:
    """Start a new attempt. A late worker from the previous attempt cannot stash."""
    with _CALL_LOCK:
        return _bump_generation(key)


def current_generation(key: AskKey) -> int | None:
    with _CALL_LOCK:
        return _GENERATION.get(key)


def remember_answer(key: AskKey, generation: int, text: str) -> None:
    """Keep a finished answer even if the script dies before session state is written."""
    with _CALL_LOCK:
        if _GENERATION.get(key) == generation:
            _STASH[key] = (generation, text)


def peek_answer(key: AskKey) -> str | None:
    with _CALL_LOCK:
        item = _STASH.get(key)
        if item is None or _GENERATION.get(key) != item[0]:
            return None
        return item[1]


def generation_pending(key: AskKey) -> bool:
    with _CALL_LOCK:
        current = _PENDING.get(key)
        return current is not None and current[0] == _GENERATION.get(key)


def invalidate_answer(key: AskKey) -> None:
    """The look-up failed. Ignore a worker that finishes after the error is stored."""
    with _CALL_LOCK:
        _bump_generation(key)


def _claim_log_stage(key: AskKey, stage: str) -> bool:
    """True only the first time this attempt logs ``stage``."""
    with _CALL_LOCK:
        claimed = _CLAIMED.setdefault(key, set())
        token = (_GENERATION.get(key), stage)
        if token in claimed:
            return False
        claimed.add(token)
        return True


def drop_answer(key: AskKey) -> None:
    """The reply is in the transcript. The stash is no longer the source of truth."""
    with _CALL_LOCK:
        _STASH.pop(key, None)
        _PENDING.pop(key, None)
        _release_pool(key)


def call_once(key: AskKey, fn: Callable[[], Any], timeout_seconds: float) -> Any:
    """Run ``fn`` once per generation. A later pass waits on that same call."""
    with _CALL_LOCK:
        generation = _GENERATION.get(key)
        if generation is None:
            generation = _bump_generation(key)
        current = _PENDING.get(key)
        if current is None or current[0] != generation:
            pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ask-model")
            future: Future[Any] = pool.submit(fn)
            _PENDING[key] = (generation, future)
            _POOLS[key] = pool
            waiting = future
        else:
            waiting = current[1]
    try:
        return waiting.result(timeout=timeout_seconds)
    except FuturesTimeout as exc:
        raise AskTimeoutError(f"Look-up exceeded {timeout_seconds:.0f} seconds") from exc


def handoff_model_result(question: str, answer: str) -> str:
    """Handoff after the worker returns. Tests interrupt here; the stash still holds the text."""
    del question
    return answer


def run_model_once(
    key: AskKey,
    fn: Callable[[], str],
    timeout_seconds: float,
    *,
    question: str,
    resuming: bool,
    retrieval_ms: float | None = None,
) -> str:
    """Return the model text once. A stashed answer is not a second model call.

    Story: a stopped pass already has the text, or this pass waits on the one call.
    Steps: read the stash, log start once, wait on the call, log end once.
    """
    # Step 1: a stopped pass already finished the model.
    stashed = peek_answer(key)
    if stashed is not None:
        if resuming:
            log_ask_stage("resume", attempt=attempt_log_id(key), source="stash")
        return stashed
    # Step 2: one start line, even if two passes wait on the same call.
    if _claim_log_stage(key, "model_call_start"):
        log_ask_stage("model_call_start", attempt=attempt_log_id(key), elapsed_ms=retrieval_ms)
    started = time.perf_counter()
    text = call_once(key, fn, timeout_seconds)
    answer = text if isinstance(text, str) else ""
    # Step 3: log end before a session write a pending rerun can interrupt.
    if _claim_log_stage(key, "model_call_end"):
        log_ask_stage(
            "model_call_end",
            attempt=attempt_log_id(key),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )
    return handoff_model_result(question, answer)


def queue_question(state: SessionState, text: str, *, now: float | None = None) -> bool:
    """Queue stripped text once. False when it is empty or a duplicate."""
    question = (text or "").strip()
    if not question:
        return False
    moment = time.monotonic() if now is None else now
    if _duplicate_question(state, question, now=moment):
        state[CLEAR_ASK_BOX] = True
        return False
    state[QUEUED_QUESTION] = question
    state[LAST_QUEUED_QUESTION] = (question, moment)
    state[CLEAR_ASK_BOX] = True
    return True


def _duplicate_question(state: SessionState, question: str, *, now: float) -> bool:
    """True when this text is already queued, in flight, or was queued moments ago."""
    if (state.get(QUEUED_QUESTION) or "").strip() == question:
        return True
    if (state.get(ASK_INFLIGHT) or "").strip() == question:
        return True
    raw = state.get(LAST_QUEUED_QUESTION)
    if not isinstance(raw, tuple) or len(raw) != 2 or not isinstance(raw[0], str):
        return False
    try:
        queued_at = float(raw[1])
    except (TypeError, ValueError):
        return False
    return raw[0] == question and (now - queued_at) < REPEAT_ASK_WINDOW_S


def note_started(state: SessionState, question: str) -> None:
    """This pass is running the look-up. A later pass can see that it was abandoned."""
    state[ASK_INFLIGHT] = (question or "").strip()


def reply_is_stored(messages: Any, question: str) -> bool:
    """True when the latest user turn of this exact text already has a reply."""
    start = _latest_user_index(messages, (question or "").strip())
    if start is None or not isinstance(messages, list):
        return False
    return any(
        isinstance(message, dict) and message.get("role") == "assistant"
        for message in messages[start + 1 :]
    )


def user_turn_open(messages: Any, question: str) -> bool:
    """True when this text is the latest user turn and the reply is not stored yet."""
    text = (question or "").strip()
    return _latest_user_index(messages, text) is not None and not reply_is_stored(messages, text)


def _latest_user_index(messages: Any, question: str) -> int | None:
    if not isinstance(messages, list):
        return None
    found: int | None = None
    for index, message in enumerate(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            if (message.get("content") or "") == question:
                found = index
    return found


def finish_question(state: SessionState, question: str, *, now: float | None = None) -> None:
    """The reply is stored. Drop the queue and keep a short duplicate window."""
    text = (question or "").strip()
    state[ASK_INFLIGHT] = ""
    if (state.get(QUEUED_QUESTION) or "").strip() == text:
        state.pop(QUEUED_QUESTION, None)
    if not text:
        return
    state[LAST_QUEUED_QUESTION] = (text, time.monotonic() if now is None else now)


def start_or_resume_attempt(question: str) -> AskStart:
    """Open a new attempt, or pick up the one a rerun stopped mid look-up.

    Story: a look-up can stop mid way. The next pass finishes that attempt once.
    Steps: key the attempt, resume an unfinished one, or start a new one.
    Downstream: the chat look-up starts or resumes the attempt, then stores the reply.
    """
    ask_key = ask_key_for(question)
    resuming = (st.session_state.get(ASK_INFLIGHT) or "").strip() == question
    if resuming:
        # Step 1: the previous pass was stopped mid look-up. Finish it once.
        log_ask_stage("abandoned", attempt=attempt_log_id(ask_key), reason="unfinished")
        generation = current_generation(ask_key)
        if generation is None:
            generation = open_generation(ask_key)
    else:
        # Step 2: a fresh Send. Mark in flight, then open a new generation.
        note_started(st.session_state, question)
        generation = open_generation(ask_key)
    return AskStart(
        question=question,
        ask_key=ask_key,
        generation=generation,
        resuming=resuming,
        log_id=attempt_log_id(ask_key),
    )


def ask_key_for(question: str) -> AskKey:
    """Stash key for this browser session and question."""
    ctx = get_script_run_ctx()
    session_id = str(getattr(ctx, "session_id", "") or "")
    return session_id, (question or "").strip()


def finish_ask(question: str) -> None:
    """The reply is stored. A late second Enter or Ask of this text stays quiet."""
    drop_answer(ask_key_for(question))
    finish_question(st.session_state, question)
