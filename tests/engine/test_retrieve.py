"""Pin find_candidates and keep_top_k behaviour with fakes.

These tests lock today's pages, score order, and mode strings so a cleanup
refactor cannot change retrieval outcomes by accident.
"""

from __future__ import annotations

from ai_doc.rag.chunking.chunk import Chunk
from ai_doc.rag.retrieve import (
    RetrievalConfig,
    SearchIndexes,
    find_candidates,
    first_stage_retrieval,
    hybrid_rrf_search,
    hybrid_search,
    keep_top_k,
    rerank,
)


def _doc(text: str, *, page: int, start_index: int = 0, section: str | None = None) -> Chunk:
    metadata: dict = {"page": page, "start_index": start_index}
    if section is not None:
        metadata["section"] = section
    return Chunk(page_content=text, metadata=metadata)


def _config(**overrides: object) -> RetrievalConfig:
    base = dict(
        top_k=3,
        fetch_k=10,
        early_page_max=5,
        bm25_fetch_k=10,
        rrf_k=60,
        dense_weight=1.0,
        bm25_weight=1.0,
        reranker_top_n=5,
        section_aware_enabled=False,
        section_aware_boost=1.5,
        section_aware_min_chunks=2,
        max_chunks_per_page=0,
        dedupe_similar_chunks=False,
        dedupe_prefix_chars=180,
    )
    base.update(overrides)
    return RetrievalConfig(**base)  # type: ignore[arg-type]


class FakeVectorStore:
    """Returns a fixed dense ranking for every query."""

    def __init__(self, ranked: list[tuple[Chunk, float]]) -> None:
        self._ranked = list(ranked)
        self.search_calls = 0

    def similarity_search_with_score(self, query: str, k: int):
        self.search_calls += 1
        return self._ranked[:k]


class FakeBM25:
    """Returns a fixed score vector aligned with the chunk list."""

    def __init__(self, scores: list[float]) -> None:
        self._scores = list(scores)

    def get_scores(self, tokens: list[str]) -> list[float]:
        return list(self._scores)


def _contents(ranked: list[tuple[Chunk, float]]) -> list[str]:
    return [doc.page_content for doc, _score in ranked]


def _scores(ranked: list[tuple[Chunk, float]]) -> list[float]:
    return [score for _doc, score in ranked]


def _indexes(store, chunks, *, bm25=None, warning: str | None = None) -> SearchIndexes:
    return SearchIndexes(faiss=store, bm25=bm25, bm25_warning=warning, chunks=chunks)


def _rerank_then_keep_top_k(
    query: str,
    *,
    candidate_pool,
    mode: str,
    enable_reranker: bool,
    rerank_predict,
    config: RetrievalConfig,
):
    """Same steps the live pipeline uses: rerank, then keep top k."""
    reranked = rerank(
        query,
        candidate_pool=candidate_pool,
        mode=mode,
        enable_reranker=enable_reranker,
        rerank_predict=rerank_predict,
        config=config,
    )
    return keep_top_k(
        query,
        pool=reranked.ranked,
        mode=reranked.mode,
        reranker_warning=reranked.warning,
        config=config,
    )


def test_first_stage_falls_back_when_bm25_index_missing() -> None:
    """First stage falls back when bm25 index missing."""
    early = _doc("early page hit", page=2, start_index=1)
    late = _doc("late page hit", page=9, start_index=2)
    store = FakeVectorStore([(early, 0.2), (late, 0.1)])
    config = _config(top_k=2, fetch_k=2)

    ranked, mode, warning, diag = find_candidates(
        "term length",
        strategy="hybrid",
        indexes=_indexes(store, [early, late], warning="BM25 missing"),
        config=config,
        limit=2,
    )

    assert mode == "semantic_early_page_bm25_unavailable"
    assert warning == "BM25 missing"
    assert _contents(ranked) == ["early page hit"]
    assert _scores(ranked) == [1.0 / (1.0 + 0.2)]
    assert diag["sparse_candidates"] == 0
    assert diag["used_global_fallback"] is False
    assert store.search_calls >= 1


def test_first_stage_falls_back_on_empty_query_tokens() -> None:
    """First stage falls back on empty query tokens."""
    early = _doc("early page hit", page=1, start_index=1)
    late = _doc("late page hit", page=8, start_index=2)
    store = FakeVectorStore([(early, 0.4), (late, 0.3)])
    bm25 = FakeBM25([9.0, 1.0])
    config = _config(top_k=2, fetch_k=2)

    ranked, mode, warning, diag = find_candidates(
        "!!!",
        strategy="hybrid",
        indexes=_indexes(store, [early, late], bm25=bm25),
        config=config,
        limit=2,
    )

    assert mode == "semantic_early_page_empty_query_tokens"
    assert warning is None
    assert _contents(ranked) == ["early page hit"]
    assert diag["sparse_candidates"] == 0
    assert diag["fused_candidates"] == 1


def test_first_stage_uses_global_fallback_when_no_early_page_hits() -> None:
    """First stage uses global fallback when no early page hits."""
    late_a = _doc("late A", page=12, start_index=1)
    late_b = _doc("late B", page=15, start_index=2)
    store = FakeVectorStore([(late_a, 0.5), (late_b, 0.6)])
    config = _config(top_k=2, fetch_k=2, early_page_max=5)

    ranked, mode, warning, diag = find_candidates(
        "governing law",
        strategy="semantic",
        indexes=_indexes(store, [late_a, late_b]),
        config=config,
        limit=2,
    )

    assert mode == "semantic_global_fallback"
    assert warning is None
    assert _contents(ranked) == ["late A", "late B"]
    assert _scores(ranked) == [1.0 / (1.0 + 0.5), 1.0 / (1.0 + 0.6)]
    assert diag["early_page_candidates"] == 0
    assert diag["used_global_fallback"] is True


def test_first_stage_hybrid_rrf_fuses_dense_and_sparse() -> None:
    """First stage hybrid rrf fuses dense and sparse."""
    dense_only = _doc("dense preferred", page=2, start_index=1)
    both = _doc("both channels", page=3, start_index=2)
    sparse_only = _doc("sparse preferred", page=4, start_index=3)
    store = FakeVectorStore([(dense_only, 0.1), (both, 0.2)])
    # Sparse ranks: sparse_only, both, dense_only
    bm25 = FakeBM25([1.0, 5.0, 9.0])
    config = _config(top_k=3, fetch_k=2, bm25_fetch_k=3)

    ranked, mode, warning, diag = find_candidates(
        "both channels",
        strategy="hybrid",
        indexes=_indexes(store, [dense_only, both, sparse_only], bm25=bm25),
        config=config,
        limit=3,
    )

    assert mode == "hybrid_rrf"
    assert warning is None
    assert set(_contents(ranked)) == {"dense preferred", "both channels", "sparse preferred"}
    assert _scores(ranked) == sorted(_scores(ranked), reverse=True)
    assert diag["dense_candidates"] == 2
    assert diag["sparse_candidates"] == 3
    assert diag["used_global_fallback"] is False


def test_keep_top_k_reranker_error_keeps_first_stage_order() -> None:
    """Keep top k reranker error keeps first stage order."""
    a = _doc("alpha chunk", page=1, start_index=1)
    b = _doc("beta chunk", page=2, start_index=2)
    pool = [(a, 0.9), (b, 0.8)]
    config = _config(top_k=2, reranker_top_n=2)

    def boom(_pairs):
        raise RuntimeError("cross-encoder down")

    ranked, mode, warning = _rerank_then_keep_top_k(
        "alpha?",
        candidate_pool=pool,
        mode="hybrid_rrf",
        enable_reranker=True,
        rerank_predict=boom,
        config=config,
    )

    assert mode == "hybrid_rrf_reranked"
    assert warning is not None
    assert "Reranker unavailable" in warning
    assert _contents(ranked) == ["alpha chunk", "beta chunk"]
    assert _scores(ranked) == [0.9, 0.8]


def test_keep_top_k_section_aware_on_boosts_matching_chunks() -> None:
    """Keep top k section aware on boosts matching chunks."""
    match_a = _doc("1. Definitions text", page=1, start_index=1, section="1")
    match_b = _doc("1. More definitions", page=1, start_index=2, section="1")
    other = _doc("7. Governing law text", page=7, start_index=3, section="7")
    pool = [(other, 0.95), (match_a, 0.5), (match_b, 0.4)]
    config = _config(
        top_k=2,
        section_aware_enabled=True,
        section_aware_boost=2.0,
        section_aware_min_chunks=2,
    )

    ranked, mode, warning = _rerank_then_keep_top_k(
        "What does Section 1 say?",
        candidate_pool=pool,
        mode="hybrid_rrf",
        enable_reranker=False,
        rerank_predict=None,
        config=config,
    )

    assert _contents(ranked) == ["1. Definitions text", "1. More definitions"]
    assert _scores(ranked) == [1.0, 0.8]
    assert warning is None
    # Mode only gains the section_aware tag when the helper warns.
    assert mode == "hybrid_rrf"


def test_keep_top_k_section_aware_off_keeps_input_order() -> None:
    """Keep top k section aware off keeps input order."""
    first = _doc("first", page=1, start_index=1)
    second = _doc("second", page=2, start_index=2)
    pool = [(first, 0.7), (second, 0.6)]
    config = _config(top_k=2, section_aware_enabled=False)

    ranked, mode, warning = _rerank_then_keep_top_k(
        "What does Section 1 say?",
        candidate_pool=pool,
        mode="semantic_early_page",
        enable_reranker=False,
        rerank_predict=None,
        config=config,
    )

    assert mode == "semantic_early_page"
    assert warning is None
    assert _contents(ranked) == ["first", "second"]


def test_keep_top_k_page_cap_limits_chunks_from_one_page() -> None:
    """Keep top k page cap limits chunks from one page."""
    # finalize truncates to top_k before the page cap when section-aware is off,
    # so page diversity has to already sit inside that window.
    p1a = _doc("page1 a", page=1, start_index=1)
    p1b = _doc("page1 b", page=1, start_index=2)
    p2 = _doc("page2 a", page=2, start_index=3)
    p3 = _doc("page3 a", page=3, start_index=4)
    pool = [(p1a, 0.9), (p1b, 0.8), (p2, 0.7), (p3, 0.6)]
    config = _config(top_k=3, max_chunks_per_page=1, section_aware_enabled=False)

    ranked, mode, warning = _rerank_then_keep_top_k(
        "page cap",
        candidate_pool=pool,
        mode="hybrid_rrf",
        enable_reranker=False,
        rerank_predict=None,
        config=config,
    )

    assert mode == "hybrid_rrf"
    assert warning is None
    assert _contents(ranked) == ["page1 a", "page2 a"]
    assert [doc.metadata["page"] for doc, _ in ranked] == [1, 2]


def test_keep_top_k_dedupe_drops_near_duplicate_and_tags_mode() -> None:
    """Keep top k dedupe drops near duplicate and tags mode."""
    keep = _doc("Confidential Information means secret business data.", page=1, start_index=1)
    dup = _doc("Confidential Information means secret business data!", page=1, start_index=2)
    other = _doc("Governing law is California.", page=2, start_index=3)
    pool = [(keep, 0.9), (dup, 0.85), (other, 0.7)]
    config = _config(
        top_k=3,
        dedupe_similar_chunks=True,
        dedupe_prefix_chars=40,
        section_aware_enabled=False,
        max_chunks_per_page=0,
    )

    ranked, mode, warning = _rerank_then_keep_top_k(
        "definition",
        candidate_pool=pool,
        mode="hybrid_rrf",
        enable_reranker=False,
        rerank_predict=None,
        config=config,
    )

    assert mode == "hybrid_rrf_deduped"
    assert warning is None
    assert _contents(ranked) == [
        "Confidential Information means secret business data.",
        "Governing law is California.",
    ]
    assert _scores(ranked) == [0.9, 0.7]


def test_first_stage_retrieval_is_find_candidates_alias() -> None:
    """First stage retrieval is find candidates alias."""
    assert first_stage_retrieval is find_candidates


def test_hybrid_search_equals_hybrid_rrf_search_alias() -> None:
    """Hybrid search equals hybrid rrf search alias."""
    dense_only = _doc("dense preferred", page=2, start_index=1)
    both = _doc("both channels", page=3, start_index=2)
    sparse_only = _doc("sparse preferred", page=4, start_index=3)
    store = FakeVectorStore([(dense_only, 0.1), (both, 0.2)])
    bm25 = FakeBM25([1.0, 5.0, 9.0])
    config = _config(top_k=3, fetch_k=2, bm25_fetch_k=3)
    chunks = [dense_only, both, sparse_only]

    assert hybrid_rrf_search is hybrid_search

    named = hybrid_search(
        "both channels",
        vector_store=store,
        chunks=chunks,
        bm25_index=bm25,
        config=config,
        limit=3,
    )
    alias = hybrid_rrf_search(
        "both channels",
        vector_store=store,
        chunks=chunks,
        bm25_index=bm25,
        config=config,
        limit=3,
    )

    assert named.mode == "hybrid_rrf"
    assert alias.mode == named.mode
    assert alias.warning == named.warning
    assert dict(alias.diag) == dict(named.diag)
    assert _contents(alias.ranked) == _contents(named.ranked)
    assert _scores(alias.ranked) == _scores(named.ranked)


def test_keep_top_k_follows_rerank_order_and_page_cap() -> None:
    """Keep top k follows rerank order and page cap."""
    a = _doc("alpha chunk", page=1, start_index=1, section="1")
    b = _doc("beta chunk", page=2, start_index=2, section="2")
    c = _doc("gamma chunk", page=1, start_index=3, section="1")
    pool = [(a, 0.9), (b, 0.8), (c, 0.7)]
    config = _config(
        top_k=2,
        reranker_top_n=3,
        section_aware_enabled=True,
        section_aware_boost=2.0,
        section_aware_min_chunks=1,
        max_chunks_per_page=1,
        dedupe_similar_chunks=True,
        dedupe_prefix_chars=40,
    )

    def predict(pairs):
        # Prefer the second pair so rerank reshapes the pool.
        return [0.1, 0.9, 0.5][: len(pairs)]

    reranked = rerank(
        "What does Section 1 say?",
        candidate_pool=pool,
        mode="hybrid_rrf",
        enable_reranker=True,
        rerank_predict=predict,
        config=config,
    )
    stepped = keep_top_k(
        "What does Section 1 say?",
        pool=reranked.ranked,
        mode=reranked.mode,
        reranker_warning=reranked.warning,
        config=config,
    )

    assert _contents(stepped.ranked) == ["gamma chunk"]
    assert stepped.mode == "hybrid_rrf_reranked_deduped"
    assert stepped.warning is None
