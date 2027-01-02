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

from ai_doc.retrieve.context import build_context
from ai_doc.retrieve.find import find_candidates
from ai_doc.retrieve.narrow import narrow_to_section
from ai_doc.retrieve.rank import rank
from ai_doc.retrieve.results import (
    RETRIEVE_ERRORS,
    FirstStageResult,
    RankedPool,
    Retrieval,
    RetrievalFailed,
    SearchIndexes,
)
from ai_doc.retrieve.settings import FindSettings, RankSettings, RetrieveSettings

_LoadReranker = Callable[[str], Any]
_RerankPredict = Callable[..., object]


def retrieve(
    question: str,
    *,
    indexes: SearchIndexes,
    settings: RetrieveSettings,
    strategy: str | None = None,
    enable_reranker: bool | None = None,
    use_page_separators: bool = False,
    load_reranker: _LoadReranker | None = None,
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
    rerank_on = settings.rank.reranker.enabled if enable_reranker is None else enable_reranker
    # Step 1: the retrieve options and the reranker for this search.
    find = _find_settings(settings.find, strategy=strategy)
    rank_settings = _rank_settings(settings.rank, enable_reranker=rerank_on)
    limit = _search_limit(_candidate_limit(rank_settings), top_k=rank_settings.top_k)
    reranker = _reranker_predict(
        rank_settings,
        enable_reranker=rerank_on,
        load_reranker=load_reranker,
    )
    # Steps 2-5: find candidates, rank, narrow, then build context.
    return _run_steps(
        question,
        indexes=indexes,
        settings=settings,
        find=find,
        rank_settings=rank_settings,
        limit=limit,
        reranker=reranker,
        use_page_separators=use_page_separators,
    )


def _find_settings(find: FindSettings, *, strategy: str | None) -> FindSettings:
    """Find settings for this search, with an optional strategy override."""
    if strategy is None:
        return find
    return replace(find, strategy=strategy)


def _rank_settings(rank_settings: RankSettings, *, enable_reranker: bool) -> RankSettings:
    """Rank settings for this search, with the reranker flag applied."""
    if rank_settings.reranker.enabled == enable_reranker:
        return rank_settings
    return replace(
        rank_settings,
        reranker=replace(rank_settings.reranker, enabled=enable_reranker),
    )


def _reranker_predict(
    rank_settings: RankSettings,
    *,
    enable_reranker: bool | None = None,
    load_reranker: _LoadReranker | None = None,
) -> _RerankPredict | None:
    """The cross-encoder predict call, or None when rerank is off."""
    rerank_on = rank_settings.reranker.enabled if enable_reranker is None else enable_reranker
    if not rerank_on:
        return None
    loader = load_reranker if load_reranker is not None else _load_cross_encoder
    model_name = rank_settings.reranker.model_name

    def predict(pairs: list[tuple[str, str]]) -> object:
        return loader(model_name).predict(pairs)

    return predict


def _run_steps(
    question: str,
    *,
    indexes: SearchIndexes,
    settings: RetrieveSettings,
    find: FindSettings,
    rank_settings: RankSettings,
    limit: int,
    reranker: Callable[..., object] | None = None,
    use_page_separators: bool = False,
) -> Retrieval:
    """Find candidates, rank, narrow to the asked section, then build context.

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
        # Step 2: find candidates.
        candidates = find_candidates(
            question,
            indexes=indexes,
            settings=find,
            limit=limit,
            top_k=rank_settings.top_k,
        )
        progress = _after_search(progress, candidates)
        # Step 3: rank.
        ranked = rank(question, candidates, reranker=reranker, settings=rank_settings)
        progress = _after_ranking(progress, ranked, candidates, started=started)
        # Step 4: narrow to the asked section.
        progress, section_chunks = narrow_to_section(
            question,
            progress,
            ranked,
            indexes=indexes,
            settings=settings.narrow,
            top_k=rank_settings.top_k,
        )
        # Step 5: build context.
        return build_context(
            progress,
            ranked,
            section_chunks,
            use_page_separators=use_page_separators,
        )
    except RETRIEVE_ERRORS as error:
        raise RetrievalFailed(error, partial=progress) from error


def _candidate_limit(rank_settings: RankSettings) -> int:
    """How many first-stage candidates this search asks for."""
    if rank_settings.reranker.enabled:
        return max(rank_settings.top_k, rank_settings.reranker.top_n)
    return rank_settings.top_k


def _load_cross_encoder(model_name: str) -> Any:
    """Load the cross-encoder with no process cache. Callers may pass their own loader."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


def _search_limit(limit: int, *, top_k: int) -> int:
    """How many candidates stage 1 should return."""
    return max(1, int(limit or top_k))


def _after_search(progress: Retrieval, candidates: FirstStageResult) -> Retrieval:
    """Store first-stage diag so a later failure still shows it."""
    return replace(progress, diag=dict(candidates.diag))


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
