"""Phase D, retrieve: first-stage candidates, rerank, section filter, and context."""

from __future__ import annotations

import time
from dataclasses import replace

import streamlit as st

from ai_doc.rag.citations import assemble_context
from ai_doc.rag.question import apply_hard_section_context_filter
from ai_doc.rag.retrieve import finalize_retrieval, first_stage_retrieval
from setup.settings import DemoSettings
from shared.models import (
    LOOKUP_ERRORS,
    Ranked,
    RetrievalFailed,
    RetrievalInputs,
    Retrieved,
    elapsed_ms,
)
from shared.runtime import remaining_timeout, run_with_timeout


def retrieve_fresh(
    query: str,
    *,
    inputs: RetrievalInputs,
    settings: DemoSettings,
    retrieval_start: float,
    total_start: float,
    timeout_seconds: float,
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
            lambda: run_first_stage_retrieval(query, inputs=inputs, settings=settings),
            remaining_timeout(total_start, timeout_seconds),
        )
        partial = Retrieved(diag=dict(first_stage.diag))
        # Step 2: rerank (when on) and trim to top-k.
        raw_results, mode, reranker_warning, rerank_ms = finalize_retrieval_candidates(
            query,
            candidate_pool=first_stage.ranked,
            mode=first_stage.mode,
            enable_reranker=inputs.enable_reranker,
            settings=settings,
        )
        partial = replace(
            partial,
            mode=mode,
            warning=reranker_warning or first_stage.warning,
            rerank_ms=rerank_ms,
            retrieval_ms=elapsed_ms(retrieval_start),
        )
        for doc, score in raw_results:
            doc.metadata["similarity"] = score
        # Step 3: keep only the asked-for section when the question names one.
        context_results, filter_warning = apply_hard_section_context_filter(
            query,
            raw_results,
            all_chunks=inputs.chunks,
            top_k=settings.retrieval_config.top_k,
            enabled=settings.section_hard_context_filter,
            min_chunks=settings.section_context_min_chunks,
        )
        if filter_warning:
            partial = replace(
                partial,
                warning=" · ".join(part for part in (partial.warning, filter_warning) if part),
                mode=f"{partial.mode}_section_filtered",
            )
        # Step 4: the context the model reads.
        context = assemble_context(context_results, use_page_separators=inputs.use_page_separators)
        return replace(
            partial,
            raw_results=raw_results,
            retrieved_docs=[doc for doc, _score in context_results],
            context=context,
        )
    except LOOKUP_ERRORS as exc:
        raise RetrievalFailed(exc, partial) from exc


def run_first_stage_retrieval(query: str, *, inputs: RetrievalInputs, settings: DemoSettings):
    """First-stage hybrid or semantic candidates for one ask."""
    return first_stage_retrieval(
        query,
        strategy=inputs.strategy,
        vector_store=inputs.vector_store,
        chunks=inputs.chunks,
        bm25_index=inputs.bm25_index,
        bm25_warning=inputs.bm25_warning,
        config=settings.retrieval_config,
        candidate_limit=inputs.candidate_limit,
    )


def finalize_retrieval_candidates(
    query: str,
    *,
    candidate_pool: Ranked,
    mode: str,
    enable_reranker: bool,
    settings: DemoSettings,
) -> tuple[Ranked, str, str | None, float]:
    """Rerank and trim candidates; return ranked docs plus rerank elapsed ms."""

    def _rerank_predict(pairs):
        return get_cross_encoder(settings.reranker_model_name).predict(pairs)

    rerank_predict = _rerank_predict if enable_reranker else None
    rerank_start = time.perf_counter() if rerank_predict is not None else None
    result = finalize_retrieval(
        query,
        candidate_pool=candidate_pool,
        mode=mode,
        enable_reranker=enable_reranker,
        rerank_predict=rerank_predict,
        config=settings.retrieval_config,
    )
    rerank_ms = elapsed_ms(rerank_start) if rerank_start is not None else 0.0
    return result.ranked, result.mode, result.warning, rerank_ms


@st.cache_resource(show_spinner=False)
def get_cross_encoder(model_name: str):
    """Cache cross-encoder reranker model."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)
