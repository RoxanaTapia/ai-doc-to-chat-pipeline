"""Keep top k: trim and diversify the pool after stage 2 rerank."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ai_doc.rag.answer.citations import dedupe_similar_chunks
from ai_doc.rag.chunking.chunk import Chunk
from ai_doc.rag.chunking.sections import limit_chunks_per_page
from ai_doc.rag.config import RetrievalConfig
from ai_doc.rag.retrieve.question import apply_section_aware_retrieval

from .indexes import FinalizeResult
from .rerank import rerank


def keep_top_k(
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
    # --- Phase B: section routing or plain top-k cut ---
    section_warning: str | None = None
    if config.section_aware_enabled:
        pool, section_warning = apply_section_aware_retrieval(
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

    # --- Phase C: page diversity ---
    if config.max_chunks_per_page > 0:
        pool = limit_chunks_per_page(
            pool, top_k=config.top_k, max_per_page=config.max_chunks_per_page
        )

    # --- Phase D: near-duplicate drop ---
    if config.dedupe_similar_chunks:
        pool = dedupe_similar_chunks(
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


def finalize_retrieval(
    query: str,
    *,
    candidate_pool: list[tuple[Chunk, float]],
    mode: str,
    enable_reranker: bool,
    rerank_predict: Callable[[list[tuple[str, str]]], Any] | None,
    config: RetrievalConfig,
) -> FinalizeResult:
    """Rerank, then keep top k. Thin wrapper; result matches the old one-shot path."""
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
