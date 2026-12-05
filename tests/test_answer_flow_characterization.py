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

from answer import flow as answer_flow  # noqa: E402


def test_ask_timeout_default_min_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wall-clock look-up cap stays 90s by default, at least 1s, and 90s on bad config."""
    monkeypatch.setattr(
        answer_flow,
        "load_generation_config",
        lambda: {"timeout_seconds": 90},
    )
    assert answer_flow._ask_timeout_seconds() == 90.0

    monkeypatch.setattr(
        answer_flow,
        "load_generation_config",
        lambda: {"timeout_seconds": 0.5},
    )
    assert answer_flow._ask_timeout_seconds() == 1.0

    monkeypatch.setattr(
        answer_flow,
        "load_generation_config",
        lambda: {"timeout_seconds": "nope"},
    )
    assert answer_flow._ask_timeout_seconds() == 90.0

    def _missing() -> dict:
        raise FileNotFoundError("gone")

    monkeypatch.setattr(answer_flow, "load_generation_config", _missing)
    assert answer_flow._ask_timeout_seconds() == 90.0


def test_answer_question_early_return_messages() -> None:
    """The three early outcomes stay the same copy and the same branch order."""
    text = (DEMO_DIR / "answer" / "flow.py").read_text(encoding="utf-8")
    assert 'EMPTY_QUESTION_REPLY = "Please enter a non-empty question."' in text
    assert "_chat_blocked_user_message(uploaded_file)" in text or (
        "chat_blocked_user_message(uploaded_file)" in text
    )
    run_at = text.find("if query and query.strip() and chat_ready:")
    blocked_at = text.find("elif query is not None and not chat_ready:")
    empty_at = text.find("elif query is not None:")
    assert run_at != -1 and blocked_at != -1 and empty_at != -1
    assert run_at < blocked_at < empty_at


def test_run_ask_busy_line_order() -> None:
    """Busy-line contract: start, show answering, open surface, run busy, store."""
    text = (DEMO_DIR / "answer" / "flow.py").read_text(encoding="utf-8")
    markers = [
        "begin_ask(question)",
        "show_answering(" if "show_answering(" in text else "_show_answering(",
        "open_busy_surface(question)"
        if "open_busy_surface(question)" in text
        else "_open_busy_surface(question)",
        "run_busy(" if "run_busy(" in text else "_run_busy(",
        "store_reply(",
    ]
    positions = [text.find(marker) for marker in markers]
    assert all(pos != -1 for pos in positions)
    assert positions == sorted(positions)
