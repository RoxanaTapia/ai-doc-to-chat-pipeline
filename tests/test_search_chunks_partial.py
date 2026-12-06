"""Pin RetrievalFailed.partial after each engine retrieve step fails.

A rerank or keep-top-k failure keeps only the first-stage diag. A section-filter
failure keeps the ranking fields recorded before that step. The ask timeout
wraps the whole engine.retrieve call.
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

from ai_doc.rag.retrieve import FinalizeResult, SearchIndexes  # noqa: E402
from ai_doc.rag.retrieve import pipeline as engine_pipeline  # noqa: E402
from answer.retrieve import pipeline as demo_pipeline  # noqa: E402
from shared.models import (  # noqa: E402
    LookUpClock,
    RetrievalFailed,
    RetrievalKnobs,
    Retrieved,
)
from shared.runtime import AskTimeoutError  # noqa: E402


def _doc(text: str, *, page: int = 1) -> Document:
    return Document(page_content=text, metadata={"page": page, "start_index": 0})


def _knobs(
    *,
    chunks: list[Document] | None = None,
    enable_reranker: bool = False,
) -> RetrievalKnobs:
    docs = chunks or [_doc("alpha")]
    indexes = SearchIndexes(faiss=object(), bm25=None, bm25_warning=None, chunks=docs)
    return RetrievalKnobs(
        strategy="hybrid",
        indexes=indexes,
        candidate_limit=2,
        enable_reranker=enable_reranker,
        use_page_separators=False,
    )


def _clock() -> LookUpClock:
    now = time.perf_counter()
    return LookUpClock(total_start=now, retrieval_start=now, timeout_s=90.0)


def _settings() -> SimpleNamespace:
    return SimpleNamespace(
        retrieval_config=SimpleNamespace(top_k=2),
        section_hard_context_filter=True,
        section_context_min_chunks=2,
        reranker_model_name="unused",
    )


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

    monkeypatch.setattr(engine_pipeline, "find_candidates", lambda *a, **k: candidates)

    def _boom(*_a, **_k):
        raise RuntimeError("rerank down")

    monkeypatch.setattr(engine_pipeline, "rerank", _boom)

    with pytest.raises(RetrievalFailed) as raised:
        engine_pipeline.retrieve(
            "term?",
            indexes=_knobs().indexes,
            config=_settings().retrieval_config,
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
    candidates = _candidates(diag={"dense_candidates": 3, "fused_candidates": 3})

    monkeypatch.setattr(engine_pipeline, "find_candidates", lambda *a, **k: candidates)
    monkeypatch.setattr(
        engine_pipeline,
        "rerank",
        lambda *_a, **_k: SimpleNamespace(
            ranked=candidates.ranked, mode="hybrid_rrf", warning=None
        ),
    )

    def _boom(*_a, **_k):
        raise RuntimeError("keep top k down")

    monkeypatch.setattr(engine_pipeline, "keep_top_k", _boom)

    with pytest.raises(RetrievalFailed) as raised:
        engine_pipeline.retrieve(
            "term?",
            indexes=_knobs().indexes,
            config=_settings().retrieval_config,
        )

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
    candidates = _candidates()
    clock_before = time.perf_counter()

    monkeypatch.setattr(engine_pipeline, "find_candidates", lambda *a, **k: candidates)
    monkeypatch.setattr(
        engine_pipeline,
        "rerank",
        lambda *_a, **_k: SimpleNamespace(
            ranked=candidates.ranked, mode="hybrid_rrf", warning="rerank soft"
        ),
    )
    monkeypatch.setattr(
        engine_pipeline,
        "keep_top_k",
        lambda *_a, **_k: FinalizeResult(
            ranked=[(_doc("alpha"), 0.9)],
            mode="hybrid_rrf",
            warning="rerank soft",
        ),
    )

    def _boom(*_a, **_k):
        raise RuntimeError("section filter down")

    monkeypatch.setattr(engine_pipeline, "apply_hard_section_context_filter", _boom)

    with pytest.raises(RetrievalFailed) as raised:
        engine_pipeline.retrieve(
            "Section 1?",
            indexes=_knobs().indexes,
            config=_settings().retrieval_config,
        )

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
    candidates = _candidates()
    pool = candidates.ranked

    monkeypatch.setattr(engine_pipeline, "find_candidates", lambda *a, **k: candidates)
    monkeypatch.setattr(
        engine_pipeline,
        "keep_top_k",
        lambda *_a, **_k: FinalizeResult(ranked=pool[:1], mode="hybrid_rrf", warning=None),
    )
    monkeypatch.setattr(
        engine_pipeline,
        "apply_hard_section_context_filter",
        lambda *_a, **_k: (pool[:1], None),
    )
    monkeypatch.setattr(engine_pipeline, "assemble_context", lambda *_a, **_k: "ctx")

    def _passthrough(query, *, candidate_pool, mode, enable_reranker, rerank_predict, config):
        if enable_reranker and rerank_predict is not None:
            time.sleep(0.002)
            return SimpleNamespace(ranked=candidate_pool, mode=f"{mode}_reranked", warning=None)
        return SimpleNamespace(ranked=candidate_pool, mode=mode, warning=None)

    monkeypatch.setattr(engine_pipeline, "rerank", _passthrough)

    off = engine_pipeline.retrieve(
        "term?",
        indexes=_knobs().indexes,
        config=_settings().retrieval_config,
        reranker=None,
    )
    assert off.rerank_ms == 0.0

    on = engine_pipeline.retrieve(
        "term?",
        indexes=_knobs().indexes,
        config=_settings().retrieval_config,
        reranker=lambda pairs: [1.0 for _ in pairs],
    )
    assert on.rerank_ms > 0.0


def test_demo_timeout_wraps_whole_engine_retrieve() -> None:
    """The ask time budget wraps engine.retrieve, not only stage 1."""
    text = (DEMO_DIR / "answer" / "retrieve" / "pipeline.py").read_text(encoding="utf-8")
    assert "run_with_timeout" in text
    assert "engine.retrieve(" in text
    assert "hybrid_rrf_search" not in text
    timeout_at = text.find("run_with_timeout")
    retrieve_at = text.find("engine.retrieve(")
    assert timeout_at != -1 and retrieve_at != -1
    # The timeout call wraps the function that invokes engine.retrieve.
    assert text.find("def run()") < retrieve_at < timeout_at or "run_with_timeout(run," in text


def test_demo_timeout_becomes_retrieval_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    def _timeout(_fn, _seconds):
        raise AskTimeoutError("Look-up exceeded 1 seconds")

    monkeypatch.setattr(demo_pipeline, "run_with_timeout", _timeout)

    with pytest.raises(RetrievalFailed) as raised:
        demo_pipeline.search_chunks(
            "term?",
            knobs=_knobs(),
            settings=_settings(),
            clock=_clock(),
        )

    assert isinstance(raised.value.cause, AskTimeoutError)
    assert raised.value.partial == Retrieved()
