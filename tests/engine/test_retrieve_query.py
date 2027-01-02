"""The public retrieve entry turns retrieval settings into ranked chunks."""

from __future__ import annotations

from importlib import import_module
from types import SimpleNamespace

import pytest

from ai_doc.chunking.chunk import Chunk
from ai_doc.retrieval_settings import RetrievalConfig, RetrievalSettings
from ai_doc.retrieve import retrieve
from ai_doc.retrieve.results import (
    FirstStageResult,
    RankedPool,
    Retrieval,
    RetrieveOptions,
    SearchIndexes,
)

retrieve_mod = import_module("ai_doc.retrieve.retrieve")
_reranker_predict = retrieve_mod._reranker_predict
_retrieve_options = retrieve_mod._retrieve_options

SECTION_1_A = (
    "1. Definition of Confidential Information\n"
    "Confidential Information means any information with commercial value."
)
SECTION_1_B = (
    "1. Definition of Confidential Information\n"
    "Confidential Information includes business plans and customer lists."
)
SECTION_2 = "2. Exclusions from Confidential Information\nPublic information is not confidential."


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
        strategy="semantic",
        reranker_enabled=False,
        reranker_model_name="unused-reranker",
        hard_context_filter=True,
        context_min_chunks=2,
        context_sufficiency_guard=True,
    )
    values.update(overrides)
    return RetrievalSettings(**values)  # type: ignore[arg-type]


def _doc(text: str, *, page: int = 1, start_index: int = 0) -> Chunk:
    return Chunk(page_content=text, metadata={"page": page, "start_index": start_index})


class FakeVectorStore:
    """Returns a fixed dense ranking for every query."""

    def __init__(self, ranked: list[tuple[Chunk, float]]) -> None:
        self._ranked = list(ranked)

    def similarity_search_with_score(self, query: str, k: int):
        del query
        return self._ranked[:k]


def _stub_indexes() -> SearchIndexes:
    chunks = [
        _doc(SECTION_1_A, start_index=0),
        _doc(SECTION_1_B, start_index=80),
        _doc(SECTION_2, start_index=160),
    ]
    ranked = [(chunks[0], 0.1), (chunks[2], 0.2), (chunks[1], 0.3)]
    return SearchIndexes(
        faiss=FakeVectorStore(ranked),
        bm25=None,
        bm25_warning=None,
        chunks=chunks,
    )


def _indexes() -> SearchIndexes:
    return SearchIndexes(faiss=object(), bm25=None, bm25_warning=None, chunks=[])


def test_retrieve_options_use_top_k_when_reranker_is_off() -> None:
    """Retrieve options use top k when reranker is off."""
    options = _retrieve_options(_settings(), use_page_separators=True)
    assert options == RetrieveOptions(
        strategy="semantic",
        limit=3,
        hard_section_filter=True,
        section_min_chunks=2,
        use_page_separators=True,
    )


def test_retrieve_options_raise_the_limit_when_reranker_is_on() -> None:
    """Retrieve options raise the limit when reranker is on."""
    options = _retrieve_options(
        _settings(reranker_enabled=True),
        strategy="semantic",
        enable_reranker=True,
    )
    assert options.strategy == "semantic"
    assert options.limit == 8


def test_strategy_and_reranker_overrides_change_the_options() -> None:
    """Strategy and reranker overrides change the options."""
    options = _retrieve_options(
        _settings(strategy="hybrid", reranker_enabled=False),
        strategy="semantic",
        enable_reranker=True,
    )
    assert options.strategy == "semantic"
    assert options.limit == 8


def test_reranker_predict_is_none_when_rerank_is_off() -> None:
    """Reranker predict is none when rerank is off."""
    assert _reranker_predict(_settings(), enable_reranker=False) is None


def test_reranker_predict_uses_the_passed_loader() -> None:
    """Reranker predict uses the passed loader."""
    loaded: list[str] = []

    class FakeCrossEncoder:
        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            return [float(len(pairs))]

    def load(model_name: str) -> FakeCrossEncoder:
        loaded.append(model_name)
        return FakeCrossEncoder()

    predict = _reranker_predict(
        _settings(reranker_enabled=True, reranker_model_name="demo-reranker"),
        load_reranker=load,
    )
    assert predict is not None
    assert predict([("q", "passage")]) == [1.0]
    assert loaded == ["demo-reranker"]


def test_default_loader_fallback_loads_when_none_is_passed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default loader fallback loads when none is passed."""
    loaded: list[str] = []

    class FakeCrossEncoder:
        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            return [0.5 for _ in pairs]

    def fake_load(model_name: str) -> FakeCrossEncoder:
        loaded.append(model_name)
        return FakeCrossEncoder()

    monkeypatch.setattr(retrieve_mod, "_load_cross_encoder", fake_load)
    predict = _reranker_predict(
        _settings(reranker_enabled=True, reranker_model_name="fallback-reranker")
    )
    assert predict is not None
    assert predict([("q", "passage")]) == [0.5]
    assert loaded == ["fallback-reranker"]


def test_retrieve_uses_settings_options_for_the_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retrieve uses settings options for the search."""
    captured: dict[str, object] = {}

    def _fake_candidates(question: str, **kwargs: object) -> FirstStageResult:
        captured["question"] = question
        captured.update(kwargs)
        return FirstStageResult(ranked=[], mode="semantic", warning=None, diag={})

    monkeypatch.setattr(retrieve_mod, "find_candidates", _fake_candidates)
    monkeypatch.setattr(
        retrieve_mod,
        "rank",
        lambda *_a, **_k: RankedPool(chunks=[], mode="semantic", warning=None, rerank_ms=0.0),
    )
    monkeypatch.setattr(
        retrieve_mod,
        "narrow_to_section",
        lambda _q, progress, _ranked, **_k: (progress, []),
    )
    monkeypatch.setattr(
        retrieve_mod,
        "build_context",
        lambda progress, *_a, **_k: Retrieval(
            context="ctx",
            mode=progress.mode,
            warning=progress.warning,
            diag=progress.diag,
        ),
    )
    settings = _settings(reranker_enabled=True)
    indexes = _indexes()
    result = retrieve(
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
    assert captured["limit"] == 8
    assert captured["strategy"] == "semantic"


def test_retrieve_passes_reranker_and_page_separators_to_later_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Public retrieve passes the reranker and the page-separator option through."""
    captured: dict[str, object] = {}

    def _fake_candidates(question: str, **kwargs: object) -> FirstStageResult:
        del question, kwargs
        return FirstStageResult(ranked=[], mode="semantic", warning=None, diag={})

    def _fake_rank(question: str, candidates: FirstStageResult, **kwargs: object) -> RankedPool:
        del question, candidates
        reranker = kwargs.get("reranker")
        captured["reranker"] = reranker
        if callable(reranker):
            captured["rerank_scores"] = reranker([("term?", "passage")])
        return RankedPool(chunks=[], mode="semantic", warning=None, rerank_ms=0.0)

    def _fake_narrow(question, progress, ranked, **kwargs):
        del question, ranked, kwargs
        return progress, []

    def _fake_context(progress, ranked, section_chunks, *, options):
        del ranked, section_chunks
        captured["use_page_separators"] = options.use_page_separators
        return Retrieval(context="ctx", diag=progress.diag)

    monkeypatch.setattr(retrieve_mod, "find_candidates", _fake_candidates)
    monkeypatch.setattr(retrieve_mod, "rank", _fake_rank)
    monkeypatch.setattr(retrieve_mod, "narrow_to_section", _fake_narrow)
    monkeypatch.setattr(retrieve_mod, "build_context", _fake_context)

    loaded: list[str] = []

    class FakeCrossEncoder:
        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            return [1.0 for _ in pairs]

    def load(model_name: str) -> FakeCrossEncoder:
        loaded.append(model_name)
        return FakeCrossEncoder()

    result = retrieve(
        "term?",
        indexes=_indexes(),
        settings=_settings(reranker_enabled=True, reranker_model_name="demo-reranker"),
        use_page_separators=True,
        load_reranker=load,
    )
    assert result.context == "ctx"
    assert captured["reranker"] is not None
    assert captured["use_page_separators"] is True
    assert loaded == ["demo-reranker"]
    assert captured["rerank_scores"] == [1.0]


def test_retrieve_skips_the_reranker_when_settings_leave_it_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retrieve skips the reranker when settings leave it off."""
    captured: dict[str, object] = {}

    def _fake_candidates(question: str, **kwargs: object) -> FirstStageResult:
        captured.update(kwargs)
        return FirstStageResult(ranked=[], mode="semantic", warning=None, diag={})

    def _fake_rank(question: str, candidates: FirstStageResult, **kwargs: object) -> RankedPool:
        del question, candidates
        captured["reranker"] = kwargs.get("reranker")
        return RankedPool(chunks=[], mode="semantic", warning=None, rerank_ms=0.0)

    monkeypatch.setattr(retrieve_mod, "find_candidates", _fake_candidates)
    monkeypatch.setattr(retrieve_mod, "rank", _fake_rank)
    monkeypatch.setattr(
        retrieve_mod,
        "narrow_to_section",
        lambda _q, progress, _ranked, **_k: (progress, []),
    )
    monkeypatch.setattr(
        retrieve_mod,
        "build_context",
        lambda progress, *_a, **_k: Retrieval(context="", diag=progress.diag),
    )
    retrieve("term?", indexes=_indexes(), settings=_settings())
    assert captured["reranker"] is None
    assert captured["limit"] == 3


def test_retrieve_uses_the_injected_loader_end_to_end() -> None:
    """Retrieve uses the injected loader end to end."""
    loaded: list[str] = []

    class FakeCrossEncoder:
        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            return [float(len(passage)) for _query, passage in pairs]

    def load(model_name: str) -> FakeCrossEncoder:
        loaded.append(model_name)
        return FakeCrossEncoder()

    result = retrieve(
        "What does Section 1 define?",
        indexes=_stub_indexes(),
        settings=_settings(reranker_enabled=False, hard_context_filter=False),
        enable_reranker=True,
        load_reranker=load,
    )
    assert loaded == ["unused-reranker"]
    assert result.mode is not None
    assert result.mode.endswith("_reranked")
    assert result.context


def test_retrieve_section_filter_on_and_off() -> None:
    """Section filter on keeps the named clause. Off keeps the other hits too."""
    indexes = _stub_indexes()
    question = "What does Section 1 define?"

    filtered = retrieve(
        question,
        indexes=indexes,
        settings=_settings(hard_context_filter=True, context_min_chunks=2),
    )
    unfiltered = retrieve(
        question,
        indexes=indexes,
        settings=_settings(hard_context_filter=False),
    )

    assert "Confidential Information means" in filtered.context
    assert "Public information" not in filtered.context
    assert "Public information" in unfiltered.context
    assert filtered.retrieved_docs
    assert all("1. Definition" in doc.page_content for doc in filtered.retrieved_docs)
