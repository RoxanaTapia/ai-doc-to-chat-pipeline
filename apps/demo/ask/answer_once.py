"""Ask, answer once: one model call per question across Streamlit reruns.

Guarantees: a generation number keys each attempt. A finished answer is stashed
so a rerun that stops the script after the worker returns can store that text
without calling the model again. A late worker from a previous attempt cannot
stash. Two script passes waiting on the same call log model_call_start and
model_call_end once.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from typing import Any

from ask.stage_log import log_ask_stage
from ask.timeout import AskTimeoutError

# One in-flight model call per (session, question). A Streamlit rerun can stop
# the script after the worker has the answer; the next pass reads it here
# instead of calling the model again.
_CALL_LOCK = threading.Lock()
_GENERATION: dict[tuple[str, str], int] = {}
_STASH: dict[tuple[str, str], tuple[int, str]] = {}
_PENDING: dict[tuple[str, str], tuple[int, Future[Any]]] = {}
_POOLS: dict[tuple[str, str], ThreadPoolExecutor] = {}
_CLAIMED: dict[tuple[str, str], set[tuple[int | None, str]]] = {}


def reset_call_state() -> None:
    """Drop stashed answers and pending calls. Tests use this between cases."""
    with _CALL_LOCK:
        pools = list(_POOLS.values())
        _GENERATION.clear()
        _STASH.clear()
        _PENDING.clear()
        _POOLS.clear()
        _CLAIMED.clear()
    for pool in pools:
        pool.shutdown(wait=False, cancel_futures=False)


def _release_pool(key: tuple[str, str]) -> None:
    pool = _POOLS.pop(key, None)
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=False)


def open_generation(key: tuple[str, str]) -> int:
    """Start a new attempt. A late worker from the previous attempt cannot stash."""
    with _CALL_LOCK:
        generation = _GENERATION.get(key, 0) + 1
        _GENERATION[key] = generation
        _STASH.pop(key, None)
        _PENDING.pop(key, None)
        _CLAIMED.pop(key, None)
        _release_pool(key)
        return generation


def current_generation(key: tuple[str, str]) -> int | None:
    with _CALL_LOCK:
        return _GENERATION.get(key)


def remember_answer(key: tuple[str, str], generation: int, text: str) -> None:
    """Keep a finished answer even if the script dies before session state is written."""
    with _CALL_LOCK:
        if _GENERATION.get(key) == generation:
            _STASH[key] = (generation, text)


def peek_answer(key: tuple[str, str]) -> str | None:
    with _CALL_LOCK:
        item = _STASH.get(key)
        if item is None or _GENERATION.get(key) != item[0]:
            return None
        return item[1]


def generation_pending(key: tuple[str, str]) -> bool:
    with _CALL_LOCK:
        current = _PENDING.get(key)
        return current is not None and current[0] == _GENERATION.get(key)


def invalidate_answer(key: tuple[str, str]) -> None:
    """The look-up failed. Ignore a worker that finishes after the error is stored."""
    with _CALL_LOCK:
        _GENERATION[key] = _GENERATION.get(key, 0) + 1
        _STASH.pop(key, None)
        _PENDING.pop(key, None)
        _CLAIMED.pop(key, None)
        _release_pool(key)


def claim_log_stage(key: tuple[str, str], stage: str) -> bool:
    """True only the first time this attempt logs ``stage``.

    Two script passes can wait on one model call. Only one of them should
    write ``model_call_start`` or ``model_call_end``.
    """
    with _CALL_LOCK:
        generation = _GENERATION.get(key)
        claimed = _CLAIMED.setdefault(key, set())
        token = (generation, stage)
        if token in claimed:
            return False
        claimed.add(token)
        return True


def drop_answer(key: tuple[str, str]) -> None:
    """The reply is in the transcript. The stash is no longer the source of truth."""
    with _CALL_LOCK:
        _STASH.pop(key, None)
        _PENDING.pop(key, None)
        _release_pool(key)


def call_once(key: tuple[str, str], fn: Callable[[], Any], timeout_seconds: float) -> Any:
    """Run ``fn`` once per generation. A later pass waits on that same call."""
    with _CALL_LOCK:
        generation = _GENERATION.get(key)
        if generation is None:
            generation = _GENERATION.get(key, 0) + 1
            _GENERATION[key] = generation
            _STASH.pop(key, None)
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
    """Main-thread handoff after the worker returns and before session state is written.

    A rerun pending from the Ask click raises at the next session write and
    drops the value. Tests interrupt here. The worker has already stashed
    ``answer``, so the following pass can store it without a second model call.
    """
    del question
    return answer


def run_model_once(
    key: tuple[str, str],
    fn: Callable[[], str],
    timeout_seconds: float,
    *,
    question: str,
    resuming: bool,
    retrieval_ms: float | None = None,
) -> str:
    """Return the model text once. A stashed answer is not a second model call."""
    stashed = peek_answer(key)
    if stashed is not None:
        if resuming:
            log_ask_stage("resume", question=question, source="stash")
        return stashed
    if claim_log_stage(key, "model_call_start"):
        log_ask_stage("model_call_start", question=question, elapsed_ms=retrieval_ms)
    started = time.perf_counter()
    text = call_once(key, fn, timeout_seconds)
    answer = text if isinstance(text, str) else ""
    # Log before any session-state write. That write is where a pending Ask
    # rerun stops the script, and it does so without an Exception traceback.
    # A second pass waiting on the same call must not log the end again.
    if claim_log_stage(key, "model_call_end"):
        log_ask_stage(
            "model_call_end",
            question=question,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )
    return handoff_model_result(question, answer)
