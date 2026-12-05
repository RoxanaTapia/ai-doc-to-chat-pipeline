"""Phase D, retrieve: candidates, rerank, section filter, then context."""

from __future__ import annotations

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

from .rerank import rerank_and_trim


def search_chunks(
    question: str,
    *,
    knobs: RetrievalKnobs,
    settings: DemoSettings,
    clock: LookUpClock,
) -> Retrieved:
    """Retrieve in four steps: candidates, rerank, section filter, context.

    Story: the question becomes ranked chunks and a context the model can read.
    Steps: 1 candidates, 2 rerank, 3 section filter, 4 context.
    Downstream: a failing step raises ``RetrievalFailed`` with what was already
    known, so the developer metrics still show the diag and warnings.
    """
    found = Retrieved()  # what a failure can still show
    try:
        # Step 1: candidates. Hybrid or semantic search, under the time budget.
        candidates = find_candidates(question, knobs=knobs, settings=settings, clock=clock)
        found = Retrieved(diag=dict(candidates.diag))
        # Step 2: rerank and trim to the top k.
        ranking = rerank_and_trim(question, candidates, knobs=knobs, settings=settings)
        found = record_ranking(found, ranking, clock=clock)
        # Step 3: section filter, when the question names a section.
        in_section = filter_to_asked_section(
            question, ranking.chunks, knobs=knobs, settings=settings
        )
        found = record_section_filter(found, in_section)
        # Step 4: context. Join the chunks into the text the model reads.
        return add_context(found, ranking=ranking, in_section=in_section, knobs=knobs)
    except LOOKUP_ERRORS as error:
        raise RetrievalFailed(error, partial=found) from error


def find_candidates(
    question: str,
    *,
    knobs: RetrievalKnobs,
    settings: DemoSettings,
    clock: LookUpClock,
) -> FirstStageResult:
    """First-stage hybrid or semantic candidates, under the ask time budget."""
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
    """Store mode, warning, and timings after rerank and trim."""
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
