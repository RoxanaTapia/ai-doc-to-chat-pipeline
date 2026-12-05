"""Phase D, retrieve: the four retrieve steps search_chunks runs, in order."""

from __future__ import annotations

import time
from dataclasses import dataclass

from langchain_core.documents import Document

from ai_doc.rag import retrieve as engine
from ai_doc.rag.question import apply_hard_section_context_filter
from setup.settings import DemoSettings
from shared.models import LookUpClock, Ranking, RetrievalKnobs, SectionFilter, elapsed_ms
from shared.runtime import run_with_timeout

from .resources import cross_encoder


@dataclass(frozen=True)
class Reranked:
    """Core rerank pool plus the timer start for rerank + keep top k."""

    ranked: list[tuple[Document, float]]
    mode: str
    warning: str | None
    started_at: float | None


def hybrid_rrf_search(
    question: str,
    *,
    knobs: RetrievalKnobs,
    settings: DemoSettings,
    clock: LookUpClock,
) -> engine.FirstStageResult:
    """Stage 1: FAISS finds chunks close in meaning, BM25 finds chunks sharing
    the question's words, and RRF merges the two rankings, all under the time
    budget. With the developer's semantic switch on, only FAISS runs.

    Story: meaning search and word search feed one ranking before rerank.
    Steps: run ``find_candidates`` inside ``search``, under the ask time budget.
    Downstream: stage 2 ``rerank`` reshapes these candidates when it is on.
    """

    def search() -> engine.FirstStageResult:
        return engine.find_candidates(
            question,
            strategy=knobs.strategy,
            indexes=knobs.indexes,
            config=settings.retrieval_config,
            limit=knobs.candidate_limit,
        )

    return run_with_timeout(search, clock.seconds_left())


def rerank(
    question: str,
    candidates: engine.FirstStageResult,
    *,
    knobs: RetrievalKnobs,
    settings: DemoSettings,
) -> Reranked:
    """Stage 2: the cross-encoder re-sorts candidates when it is on.

    Story: stage 1 order is a draft; the cross-encoder reshapes it when on.
    Steps: optional predict via the core ``rerank`` pass.
    Downstream: ``keep_top_k`` cuts and diversifies this pool.
    """

    def predict(pairs):
        return cross_encoder(settings.reranker_model_name).predict(pairs)

    enable_reranker = knobs.enable_reranker
    rerank_predict = predict if enable_reranker else None
    # Start the timer only when the reranker is on; keep_top_k stops it after
    # core keep top k (same span as today's finalize_retrieval wrap).
    started_at = time.perf_counter() if enable_reranker else None
    result: engine.RerankResult = engine.rerank(
        question,
        candidate_pool=candidates.ranked,
        mode=candidates.mode,
        enable_reranker=enable_reranker,
        rerank_predict=rerank_predict,
        config=settings.retrieval_config,
    )
    return Reranked(
        ranked=result.ranked,
        mode=result.mode,
        warning=result.warning,
        started_at=started_at,
    )


def keep_top_k(
    question: str,
    reranked: Reranked,
    *,
    candidates: engine.FirstStageResult,
    settings: DemoSettings,
) -> Ranking:
    """Keep top k: section-aware boost or plain cut, page cap, then dedupe.

    Story: after rerank, trim and diversify so the model sees a tight context.
    Steps: core ``keep_top_k``, stop the rerank timer, then tag similarity.
    Downstream: the section filter and context assembly use this Ranking.
    """
    result = engine.keep_top_k(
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
