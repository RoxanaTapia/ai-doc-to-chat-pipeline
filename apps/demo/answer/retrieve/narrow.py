"""Phase D, retrieve: after rerank, keep top k and the asked section."""

from __future__ import annotations

from ai_doc.rag.question import apply_hard_section_context_filter
from ai_doc.rag.retrieve import FirstStageResult
from ai_doc.rag.retrieve import keep_top_k as core_keep_top_k
from setup.settings import DemoSettings
from shared.models import Ranking, RetrievalKnobs, SectionFilter, elapsed_ms

from .rerank import Reranked


def keep_top_k(
    question: str,
    reranked: Reranked,
    *,
    candidates: FirstStageResult,
    settings: DemoSettings,
) -> Ranking:
    """Keep top k: section-aware boost or plain cut, page cap, then dedupe.

    Story: after rerank, trim and diversify so the model sees a tight context.
    Steps: core ``keep_top_k``, stop the rerank timer, then tag similarity.
    Downstream: the section filter and context assembly use this Ranking.
    """
    result = core_keep_top_k(
        question,
        pool=reranked.ranked,
        mode=reranked.mode,
        reranker_warning=reranked.warning,
        config=settings.retrieval_config,
    )
    # Stop the timer before similarity tagging (finalize_retrieval span only).
    rerank_ms = elapsed_ms(reranked.started_at) if reranked.started_at is not None else 0.0
    chunks = result.ranked
    for doc, score in chunks:
        doc.metadata["similarity"] = score
    return Ranking(
        chunks=chunks,
        mode=result.mode,
        warning=result.warning or candidates.warning,
        rerank_ms=rerank_ms,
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
        all_chunks=knobs.indexes.chunks,
        top_k=settings.retrieval_config.top_k,
        enabled=settings.section_hard_context_filter,
        min_chunks=settings.section_context_min_chunks,
    )
    return SectionFilter(chunks=chunks, warning=warning)
