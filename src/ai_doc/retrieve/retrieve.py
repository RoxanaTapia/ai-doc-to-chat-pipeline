"""Retrieve the chunks that answer one question.

Story: a question, the indexes, and the retrieval settings become one Retrieval.
Steps: options and reranker, find candidates, rank, narrow to the asked section,
then build context.
Downstream: generate answers from ``Retrieval.context``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from ai_doc.retrieval_settings import RetrievalConfig, RetrievalSettings
from ai_doc.retrieve.context import assemble_context
from ai_doc.retrieve.indexes import FirstStageResult, SearchIndexes
from ai_doc.retrieve.rerank import rerank
from ai_doc.retrieve.results import (
    RETRIEVE_ERRORS,
    Ranked,
    RankedPool,
    Retrieval,
    RetrievalFailed,
    RetrieveOptions,
)
from ai_doc.retrieve.search import find_candidates
from ai_doc.retrieve.section_filter import apply_hard_section_context_filter
from ai_doc.retrieve.top_k import keep_top_k

LoadReranker = Callable[[str], Any]
RerankPredict = Callable[..., object]


def retrieve(
    question: str,
    *,
    indexes: SearchIndexes,
    settings: RetrievalSettings,
    strategy: str | None = None,
    enable_reranker: bool | None = None,
    use_page_separators: bool = False,
    load_reranker: LoadReranker | None = None,
) -> Retrieval:
    """Find the chunks that answer one question.

    Story: settings become retrieve options and an optional reranker, then
    search, rank, narrow, and context run. A caller may pass a cached
    cross-encoder loader. Streamlit caching stays outside this package.
    Steps: options and reranker, find candidates, rank, narrow to the asked
    section, then build context.
    Downstream: generate reads ``context``; the demo shows ``raw_results``.
    Raises: ``RetrievalFailed`` with everything learned before the failing step.
    """
    rerank_on = settings.reranker_enabled if enable_reranker is None else enable_reranker
    # Step 1: the retrieve options and the reranker for this search.
    options = retrieve_options(
        settings,
        strategy=strategy,
        enable_reranker=rerank_on,
        use_page_separators=use_page_separators,
    )
    reranker = reranker_predict(
        settings,
        enable_reranker=rerank_on,
        load_reranker=load_reranker,
    )
    progress = Retrieval()
    started = time.perf_counter()
    try:
        # Step 2: find candidates.
        candidates = _search_candidates(
            question, indexes=indexes, config=settings.config, options=options
        )
        progress = _after_search(progress, candidates)
        # Step 3: rank.
        ranked = _rank(question, candidates, reranker=reranker, config=settings.config)
        progress = _after_ranking(progress, ranked, candidates, started=started)
        # Step 4: narrow to the asked section.
        progress, section_chunks = _narrow_to_section(
            question,
            progress,
            ranked,
            indexes=indexes,
            config=settings.config,
            options=options,
        )
        # Step 5: build context.
        return _with_context(progress, ranked, section_chunks, options=options)
    except RETRIEVE_ERRORS as error:
        raise RetrievalFailed(error, partial=progress) from error


def retrieve_options(
    settings: RetrievalSettings,
    *,
    strategy: str | None = None,
    enable_reranker: bool | None = None,
    use_page_separators: bool = False,
) -> RetrieveOptions:
    """The retrieve options for one search."""
    rerank_on = settings.reranker_enabled if enable_reranker is None else enable_reranker
    return RetrieveOptions(
        strategy=settings.strategy if strategy is None else strategy,
        limit=_candidate_limit(settings, enable_reranker=rerank_on),
        hard_section_filter=settings.hard_context_filter,
        section_min_chunks=settings.context_min_chunks,
        use_page_separators=use_page_separators,
    )


def reranker_predict(
    settings: RetrievalSettings,
    *,
    enable_reranker: bool | None = None,
    load_reranker: LoadReranker | None = None,
) -> RerankPredict | None:
    """The cross-encoder predict call, or None when rerank is off."""
    rerank_on = settings.reranker_enabled if enable_reranker is None else enable_reranker
    if not rerank_on:
        return None
    loader = load_reranker if load_reranker is not None else _load_cross_encoder

    def predict(pairs: list[tuple[str, str]]) -> object:
        return loader(settings.reranker_model_name).predict(pairs)

    return predict


def run_pipeline(
    question: str,
    *,
    indexes: SearchIndexes,
    config: RetrievalConfig,
    reranker: Callable[..., object] | None = None,
    options: RetrieveOptions = RetrieveOptions(),
) -> Retrieval:
    """Turn one question into ranked chunks when the caller already has options.

    Story: meaning search and word search feed a ranking; a reranker may reshape
    it; the asked section is kept; then the chunks become one context string.
    Steps: find candidates, rank, narrow, then build context.
    Downstream: generate answers from ``context``; the demo shows ``raw_results``
    and ``diag``.
    Raises: ``RetrievalFailed`` with everything learned before the failing step.
    """
    progress = Retrieval()
    started = time.perf_counter()
    try:
        # Step 1: find candidates.
        candidates = _search_candidates(question, indexes=indexes, config=config, options=options)
        progress = _after_search(progress, candidates)
        # Step 2: rank.
        ranked = _rank(question, candidates, reranker=reranker, config=config)
        progress = _after_ranking(progress, ranked, candidates, started=started)
        # Step 3: narrow to the asked section.
        progress, section_chunks = _narrow_to_section(
            question, progress, ranked, indexes=indexes, config=config, options=options
        )
        # Step 4: build context.
        return _with_context(progress, ranked, section_chunks, options=options)
    except RETRIEVE_ERRORS as error:
        raise RetrievalFailed(error, partial=progress) from error


def _candidate_limit(settings: RetrievalSettings, *, enable_reranker: bool) -> int:
    """How many first-stage candidates this search asks for."""
    config = settings.config
    if enable_reranker:
        return max(config.top_k, config.reranker_top_n)
    return config.top_k


def _load_cross_encoder(model_name: str) -> Any:
    """Load the cross-encoder with no process cache. Callers may pass their own loader."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


def _search_limit(options: RetrieveOptions, config: RetrievalConfig) -> int:
    """How many candidates stage 1 should return."""
    return max(1, int(options.limit or config.top_k))


def _search_candidates(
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
        limit=_search_limit(options, config),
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


def _after_ranking(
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


def _narrow_to_section(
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


def _with_context(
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
