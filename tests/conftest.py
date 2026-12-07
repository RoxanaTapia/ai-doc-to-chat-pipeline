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


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark browser tests as e2e and sample-document checks as quality."""
    for item in items:
        parts = set(item.path.parts)
        if "browser" in parts:
            item.add_marker(pytest.mark.e2e)
        if "quality" in parts:
            item.add_marker(pytest.mark.quality)


@pytest.fixture(scope="session")
def sample_nda_index() -> dict:
    """FAISS index and chunks for the sample NDA, built once for the session."""
    from ai_doc.rag.index.sample import index_settings, sample_index_for

    model_name, chunk_size, chunk_overlap, header_split = index_settings()
    return sample_index_for(model_name, chunk_size, chunk_overlap, header_split)


@pytest.fixture(scope="session")
def retrieval_settings():
    """Retrieval config from configs/config.yaml."""
    from ai_doc.rag.config import load_retrieval_settings

    return load_retrieval_settings()
