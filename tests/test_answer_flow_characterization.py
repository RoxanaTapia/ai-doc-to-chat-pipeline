"""Pin Phase D flow seams before flow.py is thinned further.

Locks ask timeout, early-return copy, and busy-line call order so a later
cleanup of answer/flow.py cannot change them by accident.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
DEMO_DIR = PROJECT_ROOT / "apps" / "demo"
for folder in (SRC_DIR, DEMO_DIR):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from setup import settings as demo_settings  # noqa: E402


def test_ask_timeout_default_min_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wall-clock look-up cap stays 90s by default, at least 1s, and 90s on bad config."""
    monkeypatch.setattr(
        demo_settings,
        "load_generation_config",
        lambda: {"timeout_seconds": 90},
    )
    assert demo_settings.read_ask_timeout_seconds() == 90.0

    monkeypatch.setattr(
        demo_settings,
        "load_generation_config",
        lambda: {"timeout_seconds": 0.5},
    )
    assert demo_settings.read_ask_timeout_seconds() == 1.0

    monkeypatch.setattr(
        demo_settings,
        "load_generation_config",
        lambda: {"timeout_seconds": "nope"},
    )
    assert demo_settings.read_ask_timeout_seconds() == 90.0

    def _missing() -> dict:
        raise FileNotFoundError("gone")

    monkeypatch.setattr(demo_settings, "load_generation_config", _missing)
    assert demo_settings.read_ask_timeout_seconds() == 90.0


def test_demo_settings_carries_ask_timeout() -> None:
    demo_settings.load_demo_settings.cache_clear()
    settings = demo_settings.load_demo_settings()
    assert settings.ask_timeout_seconds == 90.0


def test_answer_question_early_return_messages() -> None:
    """The three early outcomes stay the same copy and the same branch order."""
    text = (DEMO_DIR / "answer" / "flow.py").read_text(encoding="utf-8")
    assert 'EMPTY_QUESTION_REPLY = "Please enter a non-empty question."' in text
    assert "chat_blocked_user_message(uploaded_file)" in text
    run_at = text.find("if query and query.strip() and chat_ready:")
    blocked_at = text.find("if query is not None and not chat_ready:")
    empty_at = text.find("if query is not None:", blocked_at + 1)
    assert run_at != -1 and blocked_at != -1 and empty_at != -1
    assert run_at < blocked_at < empty_at


def test_run_ask_busy_line_order() -> None:
    """Busy-line contract: start, show answering, open surface, run busy, store."""
    text = (DEMO_DIR / "answer" / "flow.py").read_text(encoding="utf-8")
    markers = [
        "start_or_resume_attempt(question)",
        "show_page_as_answering(question, slots=slots)",
        "show_question_with_typing_dots(question)",
        "run_busy(",
        "save_answer_and_repaint(",
    ]
    positions = [text.find(marker) for marker in markers]
    assert all(pos != -1 for pos in positions)
    assert positions == sorted(positions)
    assert "total_ms = typing.elapsed_ms()" in text
    assert text.find("run_busy(") < text.find("total_ms = typing.elapsed_ms()")
    assert text.find("total_ms = typing.elapsed_ms()") < text.find("show_developer_panels(")
    assert "look_up(" in text
    look_up_text = (DEMO_DIR / "answer" / "look_up.py").read_text(encoding="utf-8")
    assert "def look_up(" in look_up_text
    assert "def look_up_failed(" in look_up_text


def test_attempt_lives_beside_flow() -> None:
    """Ask attempt lifecycle is its own module with the Streamlit stop quirk documented."""
    text = (DEMO_DIR / "answer" / "attempt.py").read_text(encoding="utf-8")
    assert "def start_or_resume_attempt(" in text
    assert "def ask_key_for(" in text
    assert "def log_if_rerun_stops(" in text
    assert "RerunException" in text
    assert "StopException" in text
    assert "Story:" in text
