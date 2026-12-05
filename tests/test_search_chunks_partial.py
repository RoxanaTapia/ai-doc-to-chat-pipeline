"""Pin RetrievalFailed.partial after each search_chunks step fails.

A rerank or keep-top-k failure keeps only the first-stage diag. A section-filter
failure keeps the ranking fields recorded before that step.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
DEMO_DIR = PROJECT_ROOT / "apps" / "demo"
for folder in (SRC_DIR, DEMO_DIR):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from ai_doc.rag.retrieve import FinalizeResult  # noqa: E402
from answer.retrieve import rerank as rerank_mod  # noqa: E402
from answer.retrieve import search as search_mod  # noqa: E402
from shared.models import (  # noqa: E402
    LookUpClock,
    Ranking,
    RetrievalFailed,
    RetrievalKnobs,
    Retrieved,
)


def _doc(text: str, *, page: int = 1) -> Document:
    return Document(page_content=text, metadata={"page": page, "start_index": 0})


def _knobs(*, chunks: list[Document] | None = None) -> RetrievalKnobs:
    docs = chunks or [_doc("alpha")]
    return RetrievalKnobs(
        strategy="hybrid",
        vector_store=object(),
        chunks=docs,
        bm25_index=None,
        bm25_warning=None,
        candidate_limit=2,
        enable_reranker=False,
        use_page_separators=False,
    )


def _clock() -> LookUpClock:
    now = time.perf_counter()
    return LookUpClock(total_start=now, retrieval_start=now, timeout_s=90.0)


def _candidates(*, diag: dict[str, int] | None = None):
    ranked = [(_doc("alpha"), 0.9), (_doc("beta", page=2), 0.8)]
    return SimpleNamespace(
        ranked=ranked,
        mode="hybrid_rrf",
        warning=None,
        diag=diag or {"dense_candidates": 2, "sparse_candidates": 0},
    )


def test_rerank_failure_partial_keeps_first_stage_diag_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidates = _candidates(diag={"dense_candidates": 3, "fused_candidates": 3})

    monkeypatch.setattr(search_mod, "hybrid_candidates", lambda *a, **k: candidates)

    def _boom(*_a, **_k):
        raise RuntimeError("rerank down")

    monkeypatch.setattr(search_mod, "rerank", _boom)

    with pytest.raises(RetrievalFailed) as raised:
        search_mod.search_chunks("term?", knobs=_knobs(), settings=object(), clock=_clock())

    assert raised.value.partial == Retrieved(diag=dict(candidates.diag))
    assert raised.value.partial.mode is None
    assert raised.value.partial.raw_results == []


def test_keep_top_k_failure_partial_keeps_first_stage_diag_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidates = _candidates(diag={"dense_candidates": 3, "fused_candidates": 3})

    monkeypatch.setattr(search_mod, "hybrid_candidates", lambda *a, **k: candidates)
    monkeypatch.setattr(
        search_mod,
        "rerank",
        lambda *_a, **_k: SimpleNamespace(
            ranked=candidates.ranked, mode="hybrid_rrf", warning=None
        ),
    )

    def _boom(*_a, **_k):
        raise RuntimeError("keep top k down")

    monkeypatch.setattr(search_mod, "keep_top_k", _boom)

    with pytest.raises(RetrievalFailed) as raised:
        search_mod.search_chunks("term?", knobs=_knobs(), settings=object(), clock=_clock())

    assert raised.value.partial == Retrieved(diag=dict(candidates.diag))
    assert raised.value.partial.mode is None
    assert raised.value.partial.raw_results == []


def test_section_filter_failure_partial_keeps_ranking_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidates = _candidates()
    ranking = Ranking(
        chunks=[(_doc("alpha"), 0.9)],
        mode="hybrid_rrf",
        warning="rerank soft",
        rerank_ms=12.5,
    )
    clock = _clock()

    monkeypatch.setattr(search_mod, "hybrid_candidates", lambda *a, **k: candidates)
    monkeypatch.setattr(
        search_mod,
        "rerank",
        lambda *_a, **_k: SimpleNamespace(
            ranked=candidates.ranked, mode="hybrid_rrf", warning=None
        ),
    )
    monkeypatch.setattr(search_mod, "keep_top_k", lambda *a, **k: ranking)

    def _boom(*_a, **_k):
        raise RuntimeError("section filter down")

    monkeypatch.setattr(search_mod, "filter_to_asked_section", _boom)

    with pytest.raises(RetrievalFailed) as raised:
        search_mod.search_chunks("Section 1?", knobs=_knobs(), settings=object(), clock=_clock())

    partial = raised.value.partial
    assert partial.diag == dict(candidates.diag)
    assert partial.mode == ranking.mode
    assert partial.warning == ranking.warning
    assert partial.rerank_ms == ranking.rerank_ms
    assert partial.retrieval_ms > 0.0
    assert partial.raw_results == []
    assert partial.context == ""
    # Same fields record_ranking would have written before the filter ran.
    expected = search_mod.record_ranking(
        Retrieved(diag=dict(candidates.diag)), ranking, clock=clock
    )
    assert partial.mode == expected.mode
    assert partial.warning == expected.warning
    assert partial.rerank_ms == expected.rerank_ms
    assert partial.diag == expected.diag


def test_rerank_ms_positive_only_when_reranker_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidates = _candidates()
    pool = candidates.ranked
    settings = SimpleNamespace(
        retrieval_config=SimpleNamespace(),
        reranker_model_name="unused",
    )

    def _core_keep(_question, *, pool, mode, reranker_warning, config):
        return FinalizeResult(ranked=pool[:1], mode=mode, warning=reranker_warning)

    monkeypatch.setattr(rerank_mod, "core_keep_top_k", _core_keep)

    off = rerank_mod.Reranked(ranked=pool, mode="hybrid_rrf", warning=None, started_at=None)
    off_ranking = rerank_mod.keep_top_k("term?", off, candidates=candidates, settings=settings)
    assert off_ranking.rerank_ms == 0.0

    started = time.perf_counter()
    time.sleep(0.002)
    on = rerank_mod.Reranked(ranked=pool, mode="hybrid_rrf", warning=None, started_at=started)
    on_ranking = rerank_mod.keep_top_k("term?", on, candidates=candidates, settings=settings)
    assert on_ranking.rerank_ms > 0.0

    # rerank() only starts the timer when the knobs say the reranker is on.
    monkeypatch.setattr(
        rerank_mod,
        "core_rerank",
        lambda *_a, **_k: SimpleNamespace(ranked=pool, mode="hybrid_rrf", warning=None),
    )
    knobs_off = _knobs()
    assert knobs_off.enable_reranker is False
    assert (
        rerank_mod.rerank("term?", candidates, knobs=knobs_off, settings=settings).started_at
        is None
    )
    knobs_on = RetrievalKnobs(
        strategy="hybrid",
        vector_store=object(),
        chunks=[_doc("alpha")],
        bm25_index=None,
        bm25_warning=None,
        candidate_limit=2,
        enable_reranker=True,
        use_page_separators=False,
    )
    assert (
        rerank_mod.rerank("term?", candidates, knobs=knobs_on, settings=settings).started_at
        is not None
    )
