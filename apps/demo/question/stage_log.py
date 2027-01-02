"""Question, stage log: one structured line per look-up stage.

Guarantees: stage names stay the ones tests and smoke already read
(start, retrieval_done, model_call_start, model_call_end, abandoned, resume,
error, and the hosted-model start, end, and timeout names). A hung hosted
call logs the timeout stage and never the end stage. Log lines carry a short
hashed attempt id. They never carry the question text.
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Callable
from typing import Any

from question.timeout import AskTimeoutError, run_with_timeout

ASK_LOGGER = logging.getLogger("ask")


def hashed_attempt_id(random_id: str) -> str:
    """First 8 hex of sha256 of a per-attempt random id. Not of the question."""
    return hashlib.sha256((random_id or "").encode("utf-8")).hexdigest()[:8]


def ensure_ask_logging() -> None:
    """Write ask-stage lines to stderr so `docker compose logs app` shows them."""
    if ASK_LOGGER.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    ASK_LOGGER.addHandler(handler)
    ASK_LOGGER.setLevel(logging.INFO)


def log_ask_stage(
    stage: str,
    *,
    attempt: str,
    elapsed_ms: float | None = None,
    **fields: Any,
) -> None:
    """One structured line per look-up stage (start, retrieval, model, error)."""
    ensure_ask_logging()
    token = (attempt or "").strip() or "unknown"
    parts = [f"stage={stage}", f"attempt={token}"]
    if elapsed_ms is not None:
        parts.append(f"elapsed_ms={elapsed_ms:.0f}")
    for key, value in fields.items():
        if value is not None:
            parts.append(f"{key}={value}")
    ASK_LOGGER.info("ask %s", " ".join(parts))


def call_with_stage_timeout(
    fn: Callable[[], Any],
    timeout_seconds: float,
    *,
    attempt: str,
    start_stage: str,
    end_stage: str,
    timeout_stage: str,
) -> Any:
    """Run ``fn`` with a timeout and one log line for start, end, or timeout.

    Used around the hosted model call, on the worker thread. A hung HTTP call
    logs the timeout stage and never the end stage. A script stopped by a rerun
    does not produce the timeout stage; the script logs ``interrupted`` or the
    next pass logs ``abandoned``.
    """
    started = time.perf_counter()
    log_ask_stage(start_stage, attempt=attempt)
    try:
        result = run_with_timeout(fn, timeout_seconds)
    except AskTimeoutError:
        log_ask_stage(
            timeout_stage,
            attempt=attempt,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            reason="AskTimeoutError",
        )
        raise
    log_ask_stage(
        end_stage,
        attempt=attempt,
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
    )
    return result
