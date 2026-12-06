"""Shared fixtures for the suite.

Pytest puts ``src`` and ``apps/demo`` on the import path.
"""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_demo_usage_caps(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep question caps from a previous run out of this test.

    The public demo defaults are small on purpose. The suite asks many
    questions in one process, so each test gets its own count file and a
    high ceiling unless that test sets a lower one.
    """
    monkeypatch.setenv("DEMO_USAGE_STORE", str(tmp_path / "usage.sqlite"))
    monkeypatch.setenv("DEMO_VISITOR_HOURLY_CAP", "100000")
    monkeypatch.setenv("DEMO_DAILY_CAP", "100000")
    from answer.generate import reset_usage_store

    reset_usage_store()
