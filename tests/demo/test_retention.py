"""Question text stays out of logs, and stored rows leave after the keep window."""

from __future__ import annotations

import hashlib
import logging
import sqlite3
from pathlib import Path

import pytest
import session_page as page
from paths import repo_root
from session_page import DEMO_DIR, LAW_QUESTION

from ask.answer_once import attempt_log_id, open_generation, reset_call_state
from ask.generate.usage_caps import (
    PRUNE_INTERVAL_SECONDS,
    UsageStore,
    prune_expired_questions,
    prune_if_due,
    question_keep_seconds,
    reset_question_retention,
    reset_usage_store,
    start_question_retention,
)
from ask.stage_log import ASK_LOGGER, hashed_attempt_id, log_ask_stage
from tour.copy.sentences import QUESTION_KEEP_DAYS

PROJECT_ROOT = repo_root()
COMPOSE_FILES = (
    PROJECT_ROOT / "deploy" / "docker-compose.yml",
    PROJECT_ROOT / "deploy" / "docker-compose.handoff.yml",
    PROJECT_ROOT / "deploy" / "docker-compose.shared-edge.yml",
)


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


def _attempt_ids(path: Path) -> set[str]:
    with sqlite3.connect(path) as conn:
        rows = conn.execute("SELECT attempt_id FROM model_calls").fetchall()
    return {str(row[0]) for row in rows}


def _insert_call(path: Path, attempt_id: str, created_at: float) -> None:
    store = UsageStore(path)
    store._conn.execute(
        "INSERT INTO model_calls (attempt_id, visitor_key, created_at) VALUES (?, ?, ?)",
        (attempt_id, "session:keep", created_at),
    )
    store._conn.commit()
    store.close()


def test_keep_window_comes_from_one_setting() -> None:
    """The prune window reads the copy fact. Caps stay on their own defaults."""
    assert QUESTION_KEEP_DAYS == 2
    assert question_keep_seconds() == QUESTION_KEEP_DAYS * 86400
    source = (PROJECT_ROOT / "apps" / "demo" / "ask" / "generate" / "usage_caps.py").read_text(
        encoding="utf-8"
    )
    assert "QUESTION_KEEP_DAYS" in source
    assert "_KEEP_SECONDS" not in source
    assert "2 * _DAY_SECONDS" not in source


def test_log_line_has_hashed_attempt_and_no_question_text() -> None:
    """Ask logs carry a short hashed attempt id, never the question."""
    question = "How long does the confidentiality obligation last?"
    lines = _capture_ask_logs()
    log_ask_stage("start", attempt="abcd1234")
    joined = " ".join(lines)
    assert "attempt=abcd1234" in joined
    assert question not in joined
    assert "question=" not in joined
    digest = hashlib.sha256(question.encode("utf-8")).hexdigest()[:8]
    assert digest not in joined
    assert hashed_attempt_id("random-attempt") != digest
    assert len(hashed_attempt_id("random-attempt")) == 8


def test_attempt_log_id_is_not_derived_from_the_question() -> None:
    """Two attempts of the same question get different hashed ids."""
    reset_call_state()
    question = "Which law applies?"
    first_key = ("session-a", question)
    second_key = ("session-b", question)
    open_generation(first_key)
    open_generation(second_key)
    first = attempt_log_id(first_key)
    second = attempt_log_id(second_key)
    digest = hashlib.sha256(question.encode("utf-8")).hexdigest()[:8]
    assert first != second
    assert first != digest
    assert second != digest
    assert question not in first
    reset_call_state()


def test_ask_logs_omit_the_question(stub_env) -> None:
    """A real look-up writes stage lines without the visitor question."""
    from streamlit.testing.v1 import AppTest

    lines = _capture_ask_logs()
    reset_usage_store()
    at = AppTest.from_file(str(DEMO_DIR / "app.py"), default_timeout=60)
    at.run(timeout=60)
    assert not at.exception
    page.ask(at, LAW_QUESTION)
    assert not at.exception
    joined = "\n".join(lines)
    assert "stage=start" in joined
    assert "attempt=" in joined
    assert LAW_QUESTION not in joined
    assert "question=" not in joined
    digest = hashlib.sha256(LAW_QUESTION.encode("utf-8")).hexdigest()[:8]
    assert digest not in joined


def test_startup_prune_removes_old_rows_and_keeps_recent_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """App start drops rows older than the keep window and leaves newer ones."""
    path = tmp_path / "usage.sqlite"
    monkeypatch.setenv("DEMO_USAGE_STORE", str(path))
    reset_usage_store()
    reset_question_retention()
    now = 1_800_000_000.0
    keep = question_keep_seconds()
    _insert_call(path, "old-question", now - keep - 10)
    _insert_call(path, "recent-question", now - 60)
    monkeypatch.setattr("ask.generate.usage_caps.time.time", lambda: now)
    start_question_retention(start_timer=False)
    kept = _attempt_ids(path)
    assert "old-question" not in kept
    assert "recent-question" in kept
    reset_question_retention()
    reset_usage_store()


def test_timer_prune_helper_is_bounded(tmp_path: Path) -> None:
    """The prune helper runs at most hourly, and the interval stays finite."""
    assert 0 < PRUNE_INTERVAL_SECONDS <= 3600
    path = tmp_path / "timer.sqlite"
    store = UsageStore(path)
    reset_question_retention()
    now = 1_800_000_000.0
    keep = question_keep_seconds()
    store.close()
    _insert_call(path, "stale", now - keep - 5)
    store = UsageStore(path)
    assert prune_if_due(now=now, store=store) is True
    assert "stale" not in _attempt_ids(path)
    _insert_call(path, "later-stale", now - keep - 5)
    assert prune_if_due(now=now + 10, store=store) is False
    assert "later-stale" in _attempt_ids(path)
    assert prune_if_due(now=now + PRUNE_INTERVAL_SECONDS, store=store) is True
    assert "later-stale" not in _attempt_ids(path)
    store.close()
    reset_question_retention()


def test_reservation_still_prunes_old_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The next model call still drops rows older than the keep window."""
    monkeypatch.setenv("DEMO_VISITOR_HOURLY_CAP", "100")
    monkeypatch.setenv("DEMO_DAILY_CAP", "100")
    path = tmp_path / "reserve.sqlite"
    now = 1_800_000_000.0
    keep = question_keep_seconds()
    _insert_call(path, "expired", now - keep - 1)
    store = UsageStore(path)
    assert store.reserve("session:keep", "fresh", now=now) == (True, None)
    kept = _attempt_ids(path)
    assert "expired" not in kept
    assert "fresh" in kept
    store.close()


def test_compose_files_rotate_container_logs() -> None:
    """Every Compose file keeps json-file logs with a size and file cap."""
    for path in COMPOSE_FILES:
        text = path.read_text(encoding="utf-8")
        assert "driver: json-file" in text
        assert "max-size:" in text
        assert "max-file:" in text


def test_prune_helper_uses_the_shared_window(tmp_path: Path) -> None:
    """prune_expired_questions uses the same keep window as reservation."""
    path = tmp_path / "helper.sqlite"
    now = 1_800_000_000.0
    keep = question_keep_seconds()
    _insert_call(path, "old", now - keep - 1)
    _insert_call(path, "new", now - 1)
    store = UsageStore(path)
    prune_expired_questions(now=now, store=store)
    kept = _attempt_ids(path)
    assert kept == {"new"}
    store.close()
