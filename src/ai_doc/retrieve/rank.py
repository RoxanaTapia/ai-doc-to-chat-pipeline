"""Rank: optional rerank, then keep top k.

Story: first-stage order is a draft; the cross-encoder may reshape it; then the pool is trimmed.
Steps: optional predict, keep top k, then tag each chunk's similarity score.
Downstream: narrow_to_section keeps the asked clause.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from ai_doc.chunking.chunk import Chunk
from ai_doc.chunking.page_cap import limit_chunks_per_page
from ai_doc.retrieval_settings import RetrievalConfig
from ai_doc.retrieve.context import _dedupe_similar_chunks
from ai_doc.retrieve.find import _doc_key, _normalize_scores
from ai_doc.retrieve.narrow import _apply_section_aware_retrieval
from ai_doc.retrieve.results import FinalizeResult, FirstStageResult, RankedPool, RerankResult

# Maximum passage length sent to the cross-encoder reranker.
_RERANKER_MAX_PASSAGE_CHARS = 2000


def _apply_reranker(
    query: str,
    candidates: list[tuple[Chunk, float]],
    *,
    top_n: int,
    top_k: int,
    predict: Callable[[list[tuple[str, str]]], Any],
) -> tuple[list[tuple[Chunk, float]], str | None]:
    """Second-stage reranking. ``predict`` scores (query, passage) pairs."""
    if not candidates:
        return [], None
    try:
        effective_top_n = max(1, int(top_n))
        limited_candidates = candidates[:effective_top_n]
        pairs = [
            (query, doc.page_content[:_RERANKER_MAX_PASSAGE_CHARS])
            for doc, _score in limited_candidates
        ]
        raw_scores = predict(pairs)
        if hasattr(raw_scores, "tolist"):
            score_values = [float(score) for score in raw_scores.tolist()]
        else:
            score_values = [float(score) for score in raw_scores]
        normalized = _normalize_scores(score_values)
        reranked = [
            (doc, normalized_score)
            for (doc, _original_score), normalized_score in zip(limited_candidates, normalized)
        ]
        reranked.sort(key=lambda item: item[1], reverse=True)

        final_results = reranked[:top_k]
        if len(final_results) < top_k:
            seen_keys = {_doc_key(doc) for doc, _score in final_results}
            for doc, score in candidates:
                key = _doc_key(doc)
                if key in seen_keys:
                    continue
                final_results.append((doc, score))
                seen_keys.add(key)
                if len(final_results) >= top_k:
                    break
        return final_results, None
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        return candidates[:top_k], (
            f"Reranker unavailable ({exc}). Falling back to first-stage ranking."
        )


def _rerank(
    query: str,
    *,
    candidate_pool: list[tuple[Chunk, float]],
    mode: str,
    enable_reranker: bool,
    rerank_predict: Callable[[list[tuple[str, str]]], Any] | None,
    config: RetrievalConfig,
) -> RerankResult:
    """Rerank: the cross-encoder re-sorts candidates when it is on.

    Stage 2 of 2: the cross-encoder re-sorts stage 1 candidates.
    Story: first-stage order is a draft; the cross-encoder reshapes it.
    Steps: optional predict, then tag the mode with ``_reranked``.
    Downstream: keep top k cuts and diversifies this pool.
    """
    pool = candidate_pool
    reranker_warning: str | None = None
    # Step 1: optional cross-encoder rerank.
    if enable_reranker and rerank_predict is not None:
        pool, reranker_warning = _apply_reranker(
            query,
            candidate_pool,
            top_n=config.reranker_top_n,
            top_k=config.top_k,
            predict=rerank_predict,
        )
        mode = f"{mode}_reranked"
    return RerankResult(ranked=pool, mode=mode, warning=reranker_warning)


def _keep_top_k(
    query: str,
    *,
    pool: list[tuple[Chunk, float]],
    mode: str,
    reranker_warning: str | None,
    config: RetrievalConfig,
) -> FinalizeResult:
    """Keep top k: section-aware boost or plain cut, page cap, then dedupe.

    Story: after rerank, trim and diversify so the model sees a tight context.
    Steps: section-aware or plain truncate, page cap, near-duplicate drop.
    Downstream: hard section filter and context assembly use this top-k.
    """
    # Step 1: section routing or plain top-k cut.
    section_warning: str | None = None
    if config.section_aware_enabled:
        pool, section_warning = _apply_section_aware_retrieval(
            query,
            pool,
            top_k=config.top_k,
            boost=config.section_aware_boost,
            min_matching=config.section_aware_min_chunks,
        )
        if section_warning:
            mode = f"{mode}_section_aware"
    else:
        pool = pool[: config.top_k]

    # Step 2: page diversity.
    if config.max_chunks_per_page > 0:
        pool = limit_chunks_per_page(
            pool, top_k=config.top_k, max_per_page=config.max_chunks_per_page
        )

    # Step 3: near-duplicate drop.
    if config.dedupe_similar_chunks:
        pool = _dedupe_similar_chunks(
            pool,
            top_k=config.top_k,
            prefix_chars=config.dedupe_prefix_chars,
        )
        mode = f"{mode}_deduped"

    combined_warning = (
        " · ".join(part for part in (reranker_warning, section_warning) if part) or None
    )
    return FinalizeResult(
        ranked=pool[: config.top_k],
        mode=mode,
        warning=combined_warning,
    )


def rank(
    question: str,
    candidates: FirstStageResult,
    *,
    reranker: Callable[..., object] | None,
    config: RetrievalConfig,
) -> RankedPool:
    """Rerank when given, keep top k, and tag each chunk's similarity score.

    Story: a reranker may reshape first-stage order; then the pool is trimmed to top k.
    Steps: rerank, keep top k, then tag each chunk's similarity score.
    Downstream: narrow_to_section keeps the asked clause.
    """
    enable_reranker = reranker is not None
    timer_start = time.perf_counter() if enable_reranker else None
    # Step 1: optional cross-encoder rerank.
    reranked = _rerank(
        question,
        candidate_pool=candidates.ranked,
        mode=candidates.mode,
        enable_reranker=enable_reranker,
        rerank_predict=reranker,
        config=config,
    )
    # Step 2: keep top k.
    top = _keep_top_k(
        question,
        pool=reranked.ranked,
        mode=reranked.mode,
        reranker_warning=reranked.warning,
        config=config,
    )
    rerank_ms = (time.perf_counter() - timer_start) * 1000.0 if timer_start is not None else 0.0
    chunks = top.ranked
    # Step 3: tag each chunk's similarity score.
    for doc, score in chunks:
        # Chunk is frozen. The metadata dict is not, so the score is written in place.
        doc.metadata["similarity"] = score
    return RankedPool(chunks=chunks, mode=top.mode, warning=top.warning, rerank_ms=rerank_ms)
