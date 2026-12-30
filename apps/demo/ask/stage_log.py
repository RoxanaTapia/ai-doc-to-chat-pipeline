"""Ask, stage log: one structured line per look-up stage.

Guarantees: stage names stay the ones tests and smoke already read
(start, retrieval_done, model_call_start, model_call_end, abandoned, resume,
error, and the hosted-model start, end, and timeout names). A hung hosted
call logs the timeout stage and never the end stage.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from ask.timeout import AskTimeoutError, run_with_timeout

ASK_LOGGER = logging.getLogger("ask")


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
    question: str,
    elapsed_ms: float | None = None,
    **fields: Any,
) -> None:
    """One structured line per question stage (start, retrieval, model, error)."""
    ensure_ask_logging()
    preview = " ".join((question or "").split())[:80]
    parts = [f"stage={stage}", f"question={preview!r}"]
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
    question: str,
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
    log_ask_stage(start_stage, question=question)
    try:
        result = run_with_timeout(fn, timeout_seconds)
    except AskTimeoutError:
        log_ask_stage(
            timeout_stage,
            question=question,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            reason="AskTimeoutError",
        )
        raise
    log_ask_stage(
        end_stage,
        question=question,
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
    )
    return result
