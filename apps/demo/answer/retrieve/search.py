"""Phase D, retrieve: first-stage candidates, then section filter and context."""

from __future__ import annotations

from dataclasses import replace

from ai_doc.rag.citations import assemble_context
from ai_doc.rag.question import apply_hard_section_context_filter
from ai_doc.rag.retrieve import first_stage_retrieval
from setup.settings import DemoSettings
from shared.models import (
    LOOKUP_ERRORS,
    LookUpClock,
    RetrievalFailed,
    RetrievalKnobs,
    Retrieved,
    elapsed_ms,
)
from shared.runtime import remaining_timeout, run_with_timeout

from .rerank import rerank_and_trim


def search_chunks(
    query: str,
    *,
    knobs: RetrievalKnobs,
    settings: DemoSettings,
    clock: LookUpClock,
) -> Retrieved:
    """Rank chunks for the question and build the context the model reads.

    Story: candidates, then rerank and trim, then a section filter, then context.
    Steps: each step below narrows the chunks the previous one returned.
    Downstream: a failing step raises ``RetrievalFailed`` with what was already
    known, so the developer metrics still show the diag and warnings.
    """
    # ``partial`` grows after each step so a failure keeps what was learned; one try spans them.
    partial = Retrieved()
    try:
        # Step 1: first-stage candidates on a worker, under the ask budget.
        first_stage = run_with_timeout(
            lambda: find_candidates(query, knobs=knobs, settings=settings),
            remaining_timeout(clock.total_start, clock.timeout_s),
        )
        partial = Retrieved(diag=dict(first_stage.diag))
        # Step 2: rerank (when on) and trim to top-k.
        raw_results, mode, reranker_warning, rerank_ms = rerank_and_trim(
            query,
            candidate_pool=first_stage.ranked,
            mode=first_stage.mode,
            enable_reranker=knobs.enable_reranker,
            settings=settings,
        )
        partial = replace(
            partial,
            mode=mode,
            warning=reranker_warning or first_stage.warning,
            rerank_ms=rerank_ms,
            retrieval_ms=elapsed_ms(clock.retrieval_start),
        )
        for doc, score in raw_results:
            doc.metadata["similarity"] = score
        # Step 3: keep only the asked-for section when the question names one.
        context_results, filter_warning = _filter_to_asked_section(
            query, raw_results, knobs=knobs, settings=settings
        )
        if filter_warning:
            partial = replace(
                partial,
                warning=" · ".join(part for part in (partial.warning, filter_warning) if part),
                mode=f"{partial.mode}_section_filtered",
            )
        # Step 4: the context the model reads.
        context = assemble_context(context_results, use_page_separators=knobs.use_page_separators)
        return replace(
            partial,
            raw_results=raw_results,
            retrieved_docs=[doc for doc, _score in context_results],
            context=context,
        )
    except LOOKUP_ERRORS as exc:
        raise RetrievalFailed(exc, partial) from exc


def find_candidates(query: str, *, knobs: RetrievalKnobs, settings: DemoSettings):
    """First-stage hybrid or semantic candidates for one ask."""
    return first_stage_retrieval(
        query,
        strategy=knobs.strategy,
        vector_store=knobs.vector_store,
        chunks=knobs.chunks,
        bm25_index=knobs.bm25_index,
        bm25_warning=knobs.bm25_warning,
        config=settings.retrieval_config,
        candidate_limit=knobs.candidate_limit,
    )


def _filter_to_asked_section(
    query: str,
    raw_results,
    *,
    knobs: RetrievalKnobs,
    settings: DemoSettings,
):
    """Keep only the asked-for section when the question names one."""
    return apply_hard_section_context_filter(
        query,
        raw_results,
        all_chunks=knobs.chunks,
        top_k=settings.retrieval_config.top_k,
        enabled=settings.section_hard_context_filter,
        min_chunks=settings.section_context_min_chunks,
    )
