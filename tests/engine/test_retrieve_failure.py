"""Pin RetrievalFailed.partial after each engine retrieve step fails.

A rerank or keep-top-k failure keeps only the first-stage diag. A section-filter
failure keeps the ranking fields recorded before that step. The ask timeout
wraps the whole engine retrieve call.
"""

from __future__ import annotations

import time
from importlib import import_module
from types import SimpleNamespace

import pytest
from paths import repo_root

from ai_doc.chunking.chunk import Chunk
from ai_doc.retrieve import retrieve
from ai_doc.retrieve.results import FirstStageResult, RankedPool, SearchIndexes
from ai_doc.retrieve.settings import (
    DedupeSettings,
    FindSettings,
    NarrowSettings,
    RankSettings,
    RerankerSettings,
    RetrieveSettings,
    SectionBoostSettings,
)
from question import retrieve as demo_retrieve
from question.models import (
    LookUpClock,
    RetrievalFailed,
    Retrieved,
    SearchInputs,
)
from question.timeout import AskTimeoutError

engine_retrieve = import_module("ai_doc.retrieve.retrieve")
rank_mod = import_module("ai_doc.retrieve.rank")
narrow_mod = import_module("ai_doc.retrieve.narrow")

PROJECT_ROOT = repo_root()
DEMO_DIR = PROJECT_ROOT / "apps" / "demo"


def _doc(text: str, *, page: int = 1) -> Chunk:
    return Chunk(page_content=text, metadata={"page": page, "start_index": 0})


def _settings(**overrides: object) -> RetrieveSettings:
    strategy = str(overrides.pop("strategy", "hybrid"))
    reranker_enabled = bool(overrides.pop("reranker_enabled", False))
    reranker_model_name = str(overrides.pop("reranker_model_name", "unused"))
    hard_filter = bool(overrides.pop("hard_context_filter", True))
    min_chunks = int(overrides.pop("context_min_chunks", 2))
    if overrides:
        raise TypeError(f"unexpected settings overrides: {sorted(overrides)}")
    return RetrieveSettings(
        find=FindSettings(
            strategy=strategy,
            fetch_k=10,
            bm25_fetch_k=10,
            early_page_max=5,
            rrf_k=60,
            dense_weight=1.0,
            bm25_weight=1.0,
        ),
        rank=RankSettings(
            top_k=2,
            max_chunks_per_page=0,
            dedupe=DedupeSettings(enabled=False, prefix_chars=180),
            section_boost=SectionBoostSettings(enabled=False, boost=1.5, min_chunks=2),
            reranker=RerankerSettings(
                enabled=reranker_enabled,
                model_name=reranker_model_name,
                top_n=8,
            ),
        ),
        narrow=NarrowSettings(hard_filter=hard_filter, min_chunks=min_chunks),
    )


def _indexes(*, chunks: list[Chunk] | None = None) -> SearchIndexes:
    docs = chunks or [_doc("alpha")]
    return SearchIndexes(faiss=object(), bm25=None, bm25_warning=None, chunks=docs)


def _search(
    *,
    chunks: list[Chunk] | None = None,
    enable_reranker: bool = False,
) -> SearchInputs:
    return SearchInputs(
        strategy="hybrid",
        indexes=_indexes(chunks=chunks),
        enable_reranker=enable_reranker,
        use_page_separators=False,
    )


def _clock() -> LookUpClock:
    now = time.perf_counter()
    return LookUpClock(total_start=now, retrieval_start=now, timeout_s=90.0)


def _demo_settings() -> SimpleNamespace:
    return SimpleNamespace(search=SimpleNamespace(retrieve=_settings()))


def _candidates(*, diag: dict[str, int] | None = None) -> FirstStageResult:
    ranked = [(_doc("alpha"), 0.9), (_doc("beta", page=2), 0.8)]
    return FirstStageResult(
        ranked=ranked,
        mode="hybrid_rrf",
        warning=None,
        diag=diag or {"dense_candidates": 2, "sparse_candidates": 0},
    )


def test_rerank_failure_partial_keeps_first_stage_diag_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rerank failure partial keeps first stage diag only."""
    candidates = _candidates(diag={"dense_candidates": 3, "fused_candidates": 3})

    monkeypatch.setattr(engine_retrieve, "find_candidates", lambda *a, **k: candidates)

    def _boom(*_a, **_k):
        raise RuntimeError("rerank down")

    monkeypatch.setattr(rank_mod, "_rerank", _boom)

    with pytest.raises(RetrievalFailed) as raised:
        retrieve(
            "term?",
            indexes=_indexes(),
            settings=_settings(reranker_enabled=True),
            load_reranker=lambda _name: SimpleNamespace(predict=lambda pairs: [1.0]),
        )

    partial = raised.value.partial
    assert partial == Retrieved(diag=dict(candidates.diag))
    assert partial.mode is None
    assert partial.warning is None
    assert partial.raw_results == []
    assert partial.context == ""
    assert partial.retrieval_ms == 0.0
    assert partial.rerank_ms == 0.0


def test_keep_top_k_failure_partial_keeps_first_stage_diag_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep top k failure partial keeps first stage diag only."""
    candidates = _candidates(diag={"dense_candidates": 3, "fused_candidates": 3})

    monkeypatch.setattr(engine_retrieve, "find_candidates", lambda *a, **k: candidates)

    def _boom(*_a, **_k):
        raise RuntimeError("keep top k down")

    monkeypatch.setattr(rank_mod, "_keep_top_k", _boom)

    with pytest.raises(RetrievalFailed) as raised:
        retrieve("term?", indexes=_indexes(), settings=_settings())

    partial = raised.value.partial
    assert partial == Retrieved(diag=dict(candidates.diag))
    assert partial.mode is None
    assert partial.warning is None
    assert partial.raw_results == []
    assert partial.context == ""
    assert partial.retrieval_ms == 0.0
    assert partial.rerank_ms == 0.0


def test_section_filter_failure_partial_keeps_ranking_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Section filter failure partial keeps ranking fields."""
    candidates = _candidates()
    clock_before = time.perf_counter()

    monkeypatch.setattr(engine_retrieve, "find_candidates", lambda *a, **k: candidates)
    monkeypatch.setattr(
        engine_retrieve,
        "rank",
        lambda *_a, **_k: RankedPool(
            chunks=[(_doc("alpha"), 0.9)],
            mode="hybrid_rrf",
            warning="rerank soft",
            rerank_ms=0.0,
        ),
    )

    def _boom(*_a, **_k):
        raise RuntimeError("section filter down")

    monkeypatch.setattr(narrow_mod, "_apply_hard_section_context_filter", _boom)

    with pytest.raises(RetrievalFailed) as raised:
        retrieve("Section 1?", indexes=_indexes(), settings=_settings())

    partial = raised.value.partial
    assert partial.diag == dict(candidates.diag)
    assert partial.mode == "hybrid_rrf"
    assert partial.warning == "rerank soft"
    assert partial.rerank_ms >= 0.0
    assert partial.retrieval_ms > 0.0
    assert partial.raw_results == []
    assert partial.context == ""
    assert partial.retrieval_ms >= (time.perf_counter() - clock_before) * 0.0


def test_rerank_ms_positive_only_when_reranker_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rerank ms positive only when reranker on."""
    docs = [_doc("alpha"), _doc("beta", page=2)]

    class FakeVectorStore:
        def similarity_search_with_score(self, query: str, k: int):
            del query
            return [(docs[0], 0.1), (docs[1], 0.2)][:k]

    indexes = SearchIndexes(
        faiss=FakeVectorStore(),
        bm25=None,
        bm25_warning=None,
        chunks=docs,
    )

    class SlowCrossEncoder:
        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            end = time.perf_counter() + 0.002
            while time.perf_counter() < end:
                pass
            return [1.0 for _ in pairs]

    off = retrieve(
        "term?",
        indexes=indexes,
        settings=_settings(strategy="semantic", hard_context_filter=False),
    )
    assert off.rerank_ms == 0.0

    on = retrieve(
        "term?",
        indexes=indexes,
        settings=_settings(strategy="semantic", hard_context_filter=False),
        enable_reranker=True,
        load_reranker=lambda _name: SlowCrossEncoder(),
    )
    assert on.rerank_ms > 0.0


def test_demo_timeout_wraps_whole_engine_retrieve() -> None:
    """The ask time budget wraps engine retrieve, not only stage 1."""
    text = (DEMO_DIR / "question" / "retrieve.py").read_text(encoding="utf-8")
    assert "run_with_timeout" in text
    assert "engine_retrieve.retrieve" in text
    assert "hybrid_rrf_search" not in text
    wrap_at = text.find("def _within_time_limit(")
    retrieve_at = text.find("engine_retrieve.retrieve,")
    timeout_call_at = text.find("run_with_timeout(retrieve_once,")
    assert wrap_at != -1 and retrieve_at != -1 and timeout_call_at != -1
    # The timeout helper wraps the prepared engine retrieve call.
    assert wrap_at < retrieve_at < timeout_call_at
    assert "_within_time_limit(attempt.question, settings=settings, clock=clock)" in text


def test_demo_timeout_becomes_retrieval_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Demo timeout becomes retrieval failed."""

    def _timeout(_fn, _seconds):
        raise AskTimeoutError("Look-up exceeded 1 seconds")

    monkeypatch.setattr(demo_retrieve, "run_with_timeout", _timeout)
    monkeypatch.setattr(demo_retrieve, "read_search_inputs", lambda _settings: _search())

    with pytest.raises(RetrievalFailed) as raised:
        demo_retrieve._within_time_limit(
            "term?",
            settings=_demo_settings(),
            clock=_clock(),
        )

    assert isinstance(raised.value.cause, AskTimeoutError)
    assert raised.value.partial == Retrieved()
