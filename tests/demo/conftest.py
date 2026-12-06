"""Shared demo fixtures."""

from __future__ import annotations

import os

import pytest


@pytest.fixture
def stub_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USE_STUB_EMBEDDINGS", "1")
    monkeypatch.setenv("DEMO_STUB_LLM", "1")
    monkeypatch.setenv("APP_PRESENTATION_MODE", "client")
    monkeypatch.setenv("USE_DUMMY_GENERATOR", "1")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("API_BASE_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
