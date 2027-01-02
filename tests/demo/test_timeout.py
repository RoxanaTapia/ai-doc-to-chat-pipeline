"""Wall-clock look-up timeout and question-stage logs."""

from __future__ import annotations

import logging
import sys
import threading
import time

import pytest

from question.answer_once import call_once, open_generation, reset_call_state
from question.stage_log import ASK_LOGGER, call_with_stage_timeout, log_ask_stage
from question.timeout import AskTimeoutError, remaining_timeout, run_with_timeout


def test_run_with_timeout_returns_quickly() -> None:
    """Run with timeout returns quickly."""
    assert run_with_timeout(lambda: "ok", 1.0) == "ok"


def test_run_with_timeout_raises_friendly_error() -> None:
    """Run with timeout raises friendly error."""

    def hang() -> str:
        threading.Event().wait(2)
        return "late"

    started = time.perf_counter()
    with pytest.raises(AskTimeoutError, match="Look-up exceeded"):
        run_with_timeout(hang, 0.05)
    assert time.perf_counter() - started < 1.0


def test_remaining_timeout_never_goes_non_positive() -> None:
    """Remaining timeout never goes non positive."""
    assert remaining_timeout(time.perf_counter() - 5.0, 1.0) == 0.1


def _capture_ask_logs() -> list[str]:
    lines: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            lines.append(record.getMessage())

    ASK_LOGGER.handlers.clear()
    ASK_LOGGER.addHandler(_Capture())
    ASK_LOGGER.setLevel(logging.INFO)
    ASK_LOGGER.propagate = False
    return lines


def test_log_ask_stage_writes_structured_fields() -> None:
    """Log ask stage writes structured fields."""
    lines = _capture_ask_logs()
    question = "How long does the confidentiality obligation last?"
    log_ask_stage(
        "retrieval_done",
        attempt="abcd1234",
        elapsed_ms=12.4,
        chunks=5,
    )
    joined = " ".join(lines)
    assert "stage=retrieval_done" in joined
    assert "elapsed_ms=12" in joined
    assert "attempt=abcd1234" in joined
    assert "question=" not in joined
    assert question not in joined


def test_anthropic_timeout_is_logged_without_an_end_line() -> None:
    """A hung model call logs the timeout stage and never the end stage."""
    lines = _capture_ask_logs()
    started = time.perf_counter()
    with pytest.raises(AskTimeoutError):
        call_with_stage_timeout(
            lambda: threading.Event().wait(2),
            0.05,
            attempt="abcd1234",
            start_stage="anthropic_call_start",
            end_stage="anthropic_call_end",
            timeout_stage="anthropic_timeout",
        )
    assert time.perf_counter() - started < 1.0
    joined = " ".join(lines)
    assert "stage=anthropic_call_start" in joined
    assert "stage=anthropic_timeout" in joined
    assert "reason=AskTimeoutError" in joined
    assert "stage=anthropic_call_end" not in joined
    assert "How long does this agreement last?" not in joined


def test_anthropic_call_logs_end_when_it_returns() -> None:
    """Anthropic call logs end when it returns."""
    lines = _capture_ask_logs()
    assert (
        call_with_stage_timeout(
            lambda: "3 years",
            1.0,
            attempt="abcd1234",
            start_stage="anthropic_call_start",
            end_stage="anthropic_call_end",
            timeout_stage="anthropic_timeout",
        )
        == "3 years"
    )
    joined = " ".join(lines)
    assert "stage=anthropic_call_start" in joined
    assert "stage=anthropic_call_end" in joined
    assert "stage=anthropic_timeout" not in joined
    assert "How long does this agreement last?" not in joined


def test_call_once_runs_the_model_once_when_a_second_pass_joins() -> None:
    """Call once runs the model once when a second pass joins."""
    reset_call_state()
    key = ("session", "How long does this agreement last?")
    open_generation(key)
    started: list[int] = []
    release = threading.Event()

    def _slow() -> str:
        started.append(1)
        assert release.wait(2)
        return "3 years"

    first: dict[str, str] = {}
    second: dict[str, str] = {}
    opener = threading.Thread(target=lambda: first.setdefault("answer", call_once(key, _slow, 2)))
    joiner = threading.Thread(
        target=lambda: second.setdefault("answer", call_once(key, lambda: "second", 2))
    )
    opener.start()
    deadline = time.perf_counter() + 2
    while not started and time.perf_counter() < deadline:
        pass
    assert started == [1]
    joiner.start()
    deadline = time.perf_counter() + 2
    while time.perf_counter() < deadline:
        frame = sys._current_frames().get(joiner.ident)
        names: list[str] = []
        while frame is not None:
            names.append(frame.f_code.co_name)
            frame = frame.f_back
        if "result" in names:
            break
    release.set()
    opener.join(timeout=2)
    joiner.join(timeout=2)
    assert first["answer"] == "3 years"
    assert second["answer"] == "3 years"
    assert started == [1]
    reset_call_state()
