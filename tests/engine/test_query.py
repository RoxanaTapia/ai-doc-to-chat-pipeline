"""The query entry turns retrieval settings into one retrieve call."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ai_doc.retrieval_settings import RetrievalConfig, RetrievalSettings
from ai_doc.retrieve import SearchIndexes, query
from ai_doc.retrieve import from_settings as query_mod
from ai_doc.retrieve.from_settings import reranker_predict, retrieve_options
from ai_doc.retrieve.results import Retrieval, RetrieveOptions


def _config(**overrides: object) -> RetrievalConfig:
    base = dict(
        top_k=3,
        fetch_k=10,
        early_page_max=5,
        bm25_fetch_k=10,
        rrf_k=60,
        dense_weight=1.0,
        bm25_weight=1.0,
        reranker_top_n=8,
        section_aware_enabled=False,
        section_aware_boost=1.5,
        section_aware_min_chunks=2,
        max_chunks_per_page=0,
        dedupe_similar_chunks=False,
        dedupe_prefix_chars=180,
    )
    base.update(overrides)
    return RetrievalConfig(**base)  # type: ignore[arg-type]


def _settings(**overrides: object) -> RetrievalSettings:
    values = dict(
        config=_config(),
        strategy="hybrid",
        reranker_enabled=False,
        reranker_model_name="unused-reranker",
        hard_context_filter=True,
        context_min_chunks=2,
        context_sufficiency_guard=True,
    )
    values.update(overrides)
    return RetrievalSettings(**values)  # type: ignore[arg-type]


def _indexes() -> SearchIndexes:
    return SearchIndexes(faiss=object(), bm25=None, bm25_warning=None, chunks=[])


def test_retrieve_options_use_top_k_when_reranker_is_off() -> None:
    """Retrieve options use top k when reranker is off."""
    options = retrieve_options(_settings(), use_page_separators=True)
    assert options == RetrieveOptions(
        strategy="hybrid",
        limit=3,
        hard_section_filter=True,
        section_min_chunks=2,
        use_page_separators=True,
    )


def test_retrieve_options_raise_the_limit_when_reranker_is_on() -> None:
    """Retrieve options raise the limit when reranker is on."""
    options = retrieve_options(
        _settings(reranker_enabled=True),
        strategy="semantic",
        enable_reranker=True,
    )
    assert options.strategy == "semantic"
    assert options.limit == 8


def test_reranker_predict_is_none_when_rerank_is_off() -> None:
    """Reranker predict is none when rerank is off."""
    assert reranker_predict(_settings(), enable_reranker=False) is None


def test_reranker_predict_uses_the_passed_loader() -> None:
    """Reranker predict uses the passed loader."""
    loaded: list[str] = []

    class FakeCrossEncoder:
        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            return [float(len(pairs))]

    def load(model_name: str) -> FakeCrossEncoder:
        loaded.append(model_name)
        return FakeCrossEncoder()

    predict = reranker_predict(
        _settings(reranker_enabled=True, reranker_model_name="demo-reranker"),
        load_reranker=load,
    )
    assert predict is not None
    assert predict([("q", "passage")]) == [1.0]
    assert loaded == ["demo-reranker"]


def test_query_calls_retrieve_with_settings_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Query calls retrieve with settings options."""
    captured: dict[str, object] = {}

    def _fake_retrieve(question: str, **kwargs: object) -> Retrieval:
        captured["question"] = question
        captured.update(kwargs)
        return Retrieval(context="ctx", mode="hybrid")

    monkeypatch.setattr(query_mod, "retrieve", _fake_retrieve)
    settings = _settings(reranker_enabled=True)
    indexes = _indexes()
    result = query(
        "term?",
        indexes=indexes,
        settings=settings,
        use_page_separators=True,
        load_reranker=lambda _name: SimpleNamespace(predict=lambda pairs: [1.0]),
    )
    assert result.context == "ctx"
    assert captured["question"] == "term?"
    assert captured["indexes"] is indexes
    assert captured["config"] is settings.config
    options = captured["options"]
    assert isinstance(options, RetrieveOptions)
    assert options.limit == 8
    assert options.use_page_separators is True
    assert captured["reranker"] is not None


def test_query_skips_the_reranker_when_settings_leave_it_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Query skips the reranker when settings leave it off."""
    captured: dict[str, object] = {}

    def _fake_retrieve(question: str, **kwargs: object) -> Retrieval:
        captured.update(kwargs)
        return Retrieval()

    monkeypatch.setattr(query_mod, "retrieve", _fake_retrieve)
    query("term?", indexes=_indexes(), settings=_settings())
    assert captured["reranker"] is None
    options = captured["options"]
    assert isinstance(options, RetrieveOptions)
    assert options.limit == 3
