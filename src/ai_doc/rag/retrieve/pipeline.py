"""One-call retrieve: find candidates, rank, narrow, then build context."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from ai_doc.rag.chunking.chunk import Chunk
from ai_doc.rag.config import RetrievalConfig
from ai_doc.rag.retrieve.context import assemble_context
from ai_doc.rag.retrieve.sections import apply_hard_section_context_filter

from .indexes import FirstStageResult, SearchIndexes
from .rerank import rerank
from .search import find_candidates
from .top_k import keep_top_k

Ranked = list[tuple[Chunk, float]]

# Errors a retrieve step may raise; the caller gets RetrievalFailed with a partial.
RETRIEVE_ERRORS = (AttributeError, KeyError, TypeError, ValueError, RuntimeError)


@dataclass(frozen=True, kw_only=True)
class RetrieveOptions:
    """Optional knobs for one retrieve call."""

    strategy: str = "hybrid"
    limit: int | None = None
    hard_section_filter: bool = True
    section_min_chunks: int = 2
    use_page_separators: bool = False


@dataclass(frozen=True)
class Retrieval:
    """What one retrieve call returns for generate and for the demo UI."""

    context: str = ""  # Text the model reads
    raw_results: Ranked = field(default_factory=list)  # Top-k before section filter
    retrieved_docs: list[Chunk] = field(default_factory=list)  # After section filter
    mode: str | None = None  # How the ranking was built
    warning: str | None = None  # Soft warnings along the path
    diag: dict[str, int] = field(default_factory=dict)  # First-stage candidate counts
    retrieval_ms: float = 0.0  # Wall time through keep top k
    rerank_ms: float = 0.0  # Rerank plus keep top k when a reranker is on


class RetrievalFailed(Exception):
    """Carries what retrieval had already learned when one of its steps failed."""

    def __init__(self, cause: BaseException, partial: Retrieval) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.partial = partial


@dataclass(frozen=True)
class _RankedPool:
    """Top-k chunks after rerank and keep top k, with mode and timing."""

    chunks: Ranked
    mode: str
    warning: str | None
    rerank_ms: float


def retrieve(
    question: str,
    *,
    indexes: SearchIndexes,
    config: RetrievalConfig,
    reranker: Callable[..., object] | None = None,
    options: RetrieveOptions = RetrieveOptions(),
) -> Retrieval:
    """Turn one question into the ranked chunks and the context the model reads.

    Story: meaning search and word search feed a ranking; a reranker may reshape
    it; the asked section is kept; then the chunks become one context string.
    Steps:
        1. Find candidates: meaning search plus word search, merged.
        2. Rank: rerank when a reranker is given, then keep the best top_k.
        3. Narrow: keep only the section the question asks about.
        4. Build context: join the chunks into the text the model reads.
    Downstream: generate answers from ``context``; the demo shows ``raw_results``
    and ``diag``.
    Raises: ``RetrievalFailed`` with everything learned before the failing step.
    """
    progress = Retrieval()
    started = time.perf_counter()
    try:
        # Step 1: Find candidates.
        candidates = _find_candidates(question, indexes=indexes, config=config, options=options)
        progress = _after_search(progress, candidates)
        # Step 2: Rank.
        ranked = _rank(question, candidates, reranker=reranker, config=config)
        progress = _after_ranking(progress, ranked, candidates, started=started)
        # Step 3: Narrow to the asked section.
        progress, section_chunks = _narrow_to_section(
            question, progress, ranked, indexes=indexes, config=config, options=options
        )
        # Step 4: Build context.
        return _with_context(progress, ranked, section_chunks, options=options)
    except RETRIEVE_ERRORS as error:
        raise RetrievalFailed(error, partial=progress) from error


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
    return find_candidates(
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
    ranked: _RankedPool,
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
