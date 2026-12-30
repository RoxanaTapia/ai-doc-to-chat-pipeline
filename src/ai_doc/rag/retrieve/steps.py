"""Helpers for one retrieve call: search, rank, narrow, then build context.

Story: retrieve runs four steps and records progress after each one.
Steps: find candidates, rank, narrow to the asked section, then join context.
Downstream: retrieve.retrieve calls these helpers in order.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace

from ai_doc.rag.config import RetrievalConfig
from ai_doc.rag.retrieve.indexes import FirstStageResult, SearchIndexes
from ai_doc.rag.retrieve.results import Ranked, Retrieval, RetrieveOptions, _RankedPool


def _candidate_limit(options: RetrieveOptions, config: RetrievalConfig) -> int:
    """How many candidates stage 1 should return."""
    return max(1, int(options.limit or config.top_k))


def _find_candidates(
    question: str,
    *,
    indexes: SearchIndexes,
    config: RetrievalConfig,
    options: RetrieveOptions,
) -> FirstStageResult:
    """Run stage 1 search with the caller's strategy and limit."""
    from ai_doc.rag.retrieve import pipeline

    return pipeline.find_candidates(
        question,
        strategy=options.strategy,
        indexes=indexes,
        config=config,
        limit=_candidate_limit(options, config),
    )


def _after_search(progress: Retrieval, candidates: FirstStageResult) -> Retrieval:
    """Store first-stage diag so a later failure still shows it."""
    return replace(progress, diag=dict(candidates.diag))


def _rank(
    question: str,
    candidates: FirstStageResult,
    *,
    reranker: Callable[..., object] | None,
    config: RetrievalConfig,
) -> _RankedPool:
    """Rerank when given, keep top k, and tag each chunk's similarity score."""
    from ai_doc.rag.retrieve import pipeline

    enable_reranker = reranker is not None
    timer_start = time.perf_counter() if enable_reranker else None
    reranked = pipeline.rerank(
        question,
        candidate_pool=candidates.ranked,
        mode=candidates.mode,
        enable_reranker=enable_reranker,
        rerank_predict=reranker,
        config=config,
    )
    top = pipeline.keep_top_k(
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
    return _RankedPool(chunks=chunks, mode=top.mode, warning=top.warning, rerank_ms=rerank_ms)


def _after_ranking(
    progress: Retrieval,
    ranked: _RankedPool,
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


def _narrow_to_section(
    question: str,
    progress: Retrieval,
    ranked: _RankedPool,
    *,
    indexes: SearchIndexes,
    config: RetrievalConfig,
    options: RetrieveOptions,
) -> tuple[Retrieval, Ranked]:
    """Keep only the asked-for section when the question names one."""
    from ai_doc.rag.retrieve import pipeline

    section_chunks, section_warning = pipeline.apply_hard_section_context_filter(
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


def _with_context(
    progress: Retrieval,
    ranked: _RankedPool,
    section_chunks: Ranked,
    *,
    options: RetrieveOptions,
) -> Retrieval:
    """Attach the pre-filter ranking and the model context string."""
    from ai_doc.rag.retrieve import pipeline

    context = pipeline.assemble_context(
        section_chunks, use_page_separators=options.use_page_separators
    )
    return replace(
        progress,
        raw_results=ranked.chunks,
        retrieved_docs=[doc for doc, _score in section_chunks],
        context=context,
    )
