"""Phase D, retrieve: hybrid search, rerank, keep top k, section filter, context."""

from __future__ import annotations

import time
from dataclasses import replace

from ai_doc.rag.citations import assemble_context
from ai_doc.rag.question import apply_hard_section_context_filter
from ai_doc.rag.retrieve import FirstStageResult, first_stage_retrieval
from setup.settings import DemoSettings
from shared.models import (
    LOOKUP_ERRORS,
    LookUpClock,
    Ranking,
    RetrievalFailed,
    RetrievalKnobs,
    Retrieved,
    SectionFilter,
    elapsed_ms,
)
from shared.runtime import remaining_timeout, run_with_timeout

from .rerank import keep_top_k, rerank


def search_chunks(
    question: str,
    *,
    knobs: RetrievalKnobs,
    settings: DemoSettings,
    clock: LookUpClock,
) -> Retrieved:
    """Retrieve in five steps named for the RAG flow.

    Story: the question becomes ranked chunks and a context the model can read.
    Steps: 1 hybrid search (meaning plus words, merged with RRF), 2 rerank,
    3 keep top k, 4 section filter, 5 context.
    Downstream: a failing step raises ``RetrievalFailed`` with what was already
    known, so the developer metrics still show the diag and warnings.
    """
    found = Retrieved()  # what a failure can still show
    try:
        # Step 1: hybrid search (meaning plus words, merged with RRF), under the
        # time budget. Semantic-only strategy skips words and RRF as today.
        candidates = hybrid_candidates(question, knobs=knobs, settings=settings, clock=clock)
        found = Retrieved(diag=dict(candidates.diag))
        # Step 2: rerank. Cross-encoder re-sorts when it is on.
        # Step 3: keep top k. Section-aware cut, page cap, dedupe.
        # Timing: when the reranker is on, measure rerank + keep_top_k together
        # (same span as today's finalize_retrieval wrap).
        rerank_start = time.perf_counter() if knobs.enable_reranker else None
        reranked = rerank(question, candidates, knobs=knobs, settings=settings)
        ranking = keep_top_k(
            question,
            reranked,
            first_stage_warning=candidates.warning,
            settings=settings,
        )
        if rerank_start is not None:
            ranking = replace(ranking, rerank_ms=elapsed_ms(rerank_start))
        found = record_ranking(found, ranking, clock=clock)
        # Step 4: section filter, when the question names a section.
        in_section = filter_to_asked_section(
            question, ranking.chunks, knobs=knobs, settings=settings
        )
        found = record_section_filter(found, in_section)
        # Step 5: context. Join the chunks into the text the model reads.
        return add_context(found, ranking=ranking, in_section=in_section, knobs=knobs)
    except LOOKUP_ERRORS as error:
        raise RetrievalFailed(error, partial=found) from error


def hybrid_candidates(
    question: str,
    *,
    knobs: RetrievalKnobs,
    settings: DemoSettings,
    clock: LookUpClock,
) -> FirstStageResult:
    """Hybrid search under the ask time budget (meaning, words, merge with RRF).

    Semantic-only strategy skips word search and RRF exactly as today.
    """
    return run_with_timeout(
        lambda: first_stage_retrieval(
            question,
            strategy=knobs.strategy,
            vector_store=knobs.vector_store,
            chunks=knobs.chunks,
            bm25_index=knobs.bm25_index,
            bm25_warning=knobs.bm25_warning,
            config=settings.retrieval_config,
            candidate_limit=knobs.candidate_limit,
        ),
        remaining_timeout(clock.total_start, clock.timeout_s),
    )


def filter_to_asked_section(
    question: str,
    ranked,
    *,
    knobs: RetrievalKnobs,
    settings: DemoSettings,
) -> SectionFilter:
    """Keep only the asked-for section when the question names one."""
    chunks, warning = apply_hard_section_context_filter(
        question,
        ranked,
        all_chunks=knobs.chunks,
        top_k=settings.retrieval_config.top_k,
        enabled=settings.section_hard_context_filter,
        min_chunks=settings.section_context_min_chunks,
    )
    return SectionFilter(chunks=chunks, warning=warning)


def record_ranking(found: Retrieved, ranking: Ranking, *, clock: LookUpClock) -> Retrieved:
    """Store mode, warning, and timings after keep top k."""
    return replace(
        found,
        mode=ranking.mode,
        warning=ranking.warning,
        rerank_ms=ranking.rerank_ms,
        retrieval_ms=elapsed_ms(clock.retrieval_start),
    )


def record_section_filter(found: Retrieved, in_section: SectionFilter) -> Retrieved:
    """Tag the mode and warning when the section filter kept a subset."""
    if not in_section.warning:
        return found
    return replace(
        found,
        warning=" · ".join(part for part in (found.warning, in_section.warning) if part),
        mode=f"{found.mode}_section_filtered",
    )


def add_context(
    found: Retrieved,
    *,
    ranking: Ranking,
    in_section: SectionFilter,
    knobs: RetrievalKnobs,
) -> Retrieved:
    """Join the kept chunks into the context string the model reads."""
    context = assemble_context(in_section.chunks, use_page_separators=knobs.use_page_separators)
    return replace(
        found,
        raw_results=ranking.chunks,
        retrieved_docs=[doc for doc, _score in in_section.chunks],
        context=context,
    )
