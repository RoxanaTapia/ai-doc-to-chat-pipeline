"""Ask timeout, the empty-question line, and the look-up modules."""

from __future__ import annotations

import pytest
from paths import repo_root

from setup import settings as demo_settings

PROJECT_ROOT = repo_root()
DEMO_DIR = PROJECT_ROOT / "apps" / "demo"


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
    """Demo settings carries ask timeout."""
    demo_settings.load_demo_settings.cache_clear()
    settings = demo_settings.load_demo_settings()
    assert settings.generate.timeout_seconds == 90.0


def test_handle_question_lives_beside_the_chat_step() -> None:
    """The live look-up stays in handle.py, and the chat step is what calls it."""
    handle_text = (DEMO_DIR / "question" / "handle.py").read_text(encoding="utf-8")
    retrieve_text = (DEMO_DIR / "question" / "retrieve.py").read_text(encoding="utf-8")
    chat_text = (DEMO_DIR / "tour" / "chat" / "answer_queued.py").read_text(encoding="utf-8")
    assert "def handle_question(" in handle_text
    assert "def _failed_answer(" in handle_text
    assert "start_or_resume_attempt(question)" in handle_text
    assert "engine_retrieve.retrieve" in retrieve_text
    assert "retrieve_settings=settings.retrieve" in chat_text
    assert "generate_settings=settings.generate" in chat_text
    assert "_ready_document(settings.index)" in chat_text
    assert "sources=settings.sources" in chat_text
    assert "save_answer_and_repaint(" in chat_text


def test_attempt_lives_beside_the_look_up() -> None:
    """Ask attempt lifecycle lives with the one-question flow."""
    text = (DEMO_DIR / "question" / "answer_once.py").read_text(encoding="utf-8")
    assert "def start_or_resume_attempt(" in text
    assert "def ask_key_for(" in text
    assert "Story:" in text
