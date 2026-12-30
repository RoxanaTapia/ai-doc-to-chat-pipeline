"""Shared fixtures for engine tests."""

from __future__ import annotations

import pytest
from llm_env import clear_provider_env


@pytest.fixture(autouse=True)
def _clear_llm_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep provider selection tests independent of the host env. No live API calls."""
    clear_provider_env(monkeypatch)
