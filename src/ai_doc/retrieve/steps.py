"""Helpers for one retrieve call: search, rank, narrow, then build context.

Story: retrieve runs four steps and records progress after each one.
Steps: find candidates, rank, narrow to the asked section, then join context.
Downstream: retrieve.retrieve calls these helpers in order.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace

from ai_doc.retrieval_settings import RetrievalConfig
from ai_doc.retrieve.context import assemble_context
from ai_doc.retrieve.indexes import FirstStageResult, SearchIndexes
from ai_doc.retrieve.rerank import rerank
from ai_doc.retrieve.results import Ranked, RankedPool, Retrieval, RetrieveOptions
from ai_doc.retrieve.search import find_candidates
from ai_doc.retrieve.section_filter import apply_hard_section_context_filter
from ai_doc.retrieve.top_k import keep_top_k


def candidate_limit(options: RetrieveOptions, config: RetrievalConfig) -> int:
    """How many candidates stage 1 should return."""
    return max(1, int(options.limit or config.top_k))


def search_candidates(
    question: str,
    *,
    indexes: SearchIndexes,
    config: RetrievalConfig,
    options: RetrieveOptions,
) -> FirstStageResult:
    """Run stage 1 search with the caller's strategy and limit."""
    return find_candidates(
        question,
        strategy=options.strategy,
        indexes=indexes,
        config=config,
        limit=candidate_limit(options, config),
    )


def after_search(progress: Retrieval, candidates: FirstStageResult) -> Retrieval:
    """Store first-stage diag so a later failure still shows it."""
    return replace(progress, diag=dict(candidates.diag))


def rank(
    question: str,
    candidates: FirstStageResult,
    *,
    reranker: Callable[..., object] | None,
    config: RetrievalConfig,
) -> RankedPool:
    """Rerank when given, keep top k, and tag each chunk's similarity score."""
    enable_reranker = reranker is not None
    timer_start = time.perf_counter() if enable_reranker else None
    reranked = rerank(
        question,
        candidate_pool=candidates.ranked,
        mode=candidates.mode,
        enable_reranker=enable_reranker,
        rerank_predict=reranker,
        config=config,
    )
    top = keep_top_k(
        question,
        pool=reranked.ranked,
        mode=reranked.mode,
        reranker_warning=reranked.warning,
        config=config,
    )
    rerank_ms = (time.perf_counter() - timer_start) * 1000.0 if timer_start is not None else 0.0
    chunks = top.ranked
    for doc, score in chunks:
        # Chunk is frozen. The metadata dict is not, so the score is written in place.
        doc.metadata["similarity"] = score
    return RankedPool(chunks=chunks, mode=top.mode, warning=top.warning, rerank_ms=rerank_ms)


def after_ranking(
    progress: Retrieval,
    ranked: RankedPool,
    candidates: FirstStageResult,
    *,
    started: float,
) -> Retrieval:
    """Record mode, warnings, and timings after ranking finishes."""
    return replace(
        progress,
        mode=ranked.mode,
        warning=ranked.warning or candidates.warning,
        rerank_ms=ranked.rerank_ms,
        retrieval_ms=(time.perf_counter() - started) * 1000.0,
    )


def narrow_to_section(
    question: str,
    progress: Retrieval,
    ranked: RankedPool,
    *,
    indexes: SearchIndexes,
    config: RetrievalConfig,
    options: RetrieveOptions,
) -> tuple[Retrieval, Ranked]:
    """Keep only the asked-for section when the question names one."""
    section_chunks, section_warning = apply_hard_section_context_filter(
        question,
        ranked.chunks,
        all_chunks=indexes.chunks,
        top_k=config.top_k,
        enabled=options.hard_section_filter,
        min_chunks=options.section_min_chunks,
    )
    if not section_warning:
        return progress, section_chunks
    joined = " · ".join(part for part in (progress.warning, section_warning) if part)
    return (
        replace(progress, warning=joined, mode=f"{progress.mode}_section_filtered"),
        section_chunks,
    )


def with_context(
    progress: Retrieval,
    ranked: RankedPool,
    section_chunks: Ranked,
    *,
    options: RetrieveOptions,
) -> Retrieval:
    """Attach the pre-filter ranking and the model context string."""
    context = assemble_context(section_chunks, use_page_separators=options.use_page_separators)
    return replace(
        progress,
        raw_results=ranked.chunks,
        retrieved_docs=[doc for doc, _score in section_chunks],
        context=context,
    )
