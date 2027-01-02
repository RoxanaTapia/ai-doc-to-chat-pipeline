"""Question, timeout: the wall-clock budget for one look-up.

Guarantees: a hung retrieve or model call raises AskTimeoutError and does not
keep the Streamlit script blocked. Seconds left on the budget never drop to zero.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from typing import Any


class AskTimeoutError(TimeoutError):
    """The retrieve-and-generate step did not finish in time."""


def remaining_timeout(started_at: float, budget_seconds: float) -> float:
    """Seconds left on a wall-clock budget, never below a short positive slice."""
    leftover = float(budget_seconds) - (time.perf_counter() - started_at)
    return max(0.1, leftover)


def run_with_timeout(fn: Callable[[], Any], timeout_seconds: float) -> Any:
    """Run ``fn`` in a worker thread; raise AskTimeoutError when it overruns.

    Do not wait for the worker on timeout. A hung model call must not keep the
    Streamlit script (and the looking-through spinner) blocked.
    """
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(fn)
    try:
        return future.result(timeout=timeout_seconds)
    except FuturesTimeout as exc:
        future.cancel()
        raise AskTimeoutError(f"Look-up exceeded {timeout_seconds:.0f} seconds") from exc
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
