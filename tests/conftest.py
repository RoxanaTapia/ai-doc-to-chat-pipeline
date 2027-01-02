"""Shared fixtures for the suite.

Pytest puts ``src`` and ``apps/demo`` on the import path.
"""

from __future__ import annotations

from pathlib import Path

import pytest

# Tests that load MiniLM or build a real FAISS index. The fast local run skips them.
_SLOW_FILES = frozenset(
    {
        "test_faiss.py",
        "test_multi_pdf_handoff.py",
    }
)
_SLOW_FIXTURES = frozenset({"sample_nda_index", "embedding_model"})
_SLOW_TESTS = frozenset({"test_embeddings_match_the_recorded_vectors"})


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
    from question.usage_caps import reset_usage_store

    reset_usage_store()


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark browser tests, sample-document checks, and tests that load the model."""
    for item in items:
        parts = set(item.path.parts)
        if "browser" in parts:
            item.add_marker(pytest.mark.browser)
            item.add_marker(pytest.mark.e2e)
        if "quality" in parts:
            item.add_marker(pytest.mark.quality)
        fixtures = set(getattr(item, "fixturenames", ()))
        if item.path.name in _SLOW_FILES or item.name in _SLOW_TESTS or fixtures & _SLOW_FIXTURES:
            item.add_marker(pytest.mark.slow)


@pytest.fixture(scope="session")
def embedding_model():
    """MiniLM embeddings, loaded once for the session."""
    from ai_doc.index.sample import embeddings_for, index_settings

    model_name, _chunk_size, _chunk_overlap, _header_split = index_settings()
    return embeddings_for(model_name)


@pytest.fixture(scope="session")
def sample_nda_index() -> dict:
    """FAISS index and chunks for the sample NDA, built once for the session."""
    from ai_doc.index.sample import index_settings, sample_index_for

    model_name, chunk_size, chunk_overlap, header_split = index_settings()
    return sample_index_for(model_name, chunk_size, chunk_overlap, header_split)


@pytest.fixture(scope="session")
def retrieval_settings():
    """Retrieval config from configs/config.yaml."""
    from ai_doc.retrieval_settings import load_retrieval_settings

    return load_retrieval_settings()


def pytest_runtest_teardown(item: pytest.Item, nextitem: pytest.Item | None) -> None:
    """Stop the shared browser after the last browser check.

    Playwright's sync API keeps an event loop on this thread. Later tests that
    call asyncio.run need that loop closed.
    """
    if "browser" not in item.path.parts:
        return
    if nextitem is not None and "browser" in nextitem.path.parts:
        return
    import browser_drive

    browser_drive.stop_browser_runtime()
