"""Phase D, retrieve: rerank, then keep top k."""

from __future__ import annotations

import time
from dataclasses import dataclass

import streamlit as st
from langchain_core.documents import Document

from ai_doc.rag.retrieve import FirstStageResult, RerankResult
from ai_doc.rag.retrieve import keep_top_k as core_keep_top_k
from ai_doc.rag.retrieve import rerank as core_rerank
from setup.settings import DemoSettings
from shared.models import Ranking, RetrievalKnobs, elapsed_ms


@dataclass(frozen=True)
class Reranked:
    """Core rerank pool plus the timer start for rerank + keep top k."""

    ranked: list[tuple[Document, float]]
    mode: str
    warning: str | None
    started_at: float | None


def rerank(
    question: str,
    candidates: FirstStageResult,
    *,
    knobs: RetrievalKnobs,
    settings: DemoSettings,
) -> Reranked:
    """Rerank: the cross-encoder re-sorts candidates when it is on.

    Story: first-stage order is a draft; the cross-encoder reshapes it when on.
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
    result: RerankResult = core_rerank(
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


@st.cache_resource(show_spinner=False)
def cross_encoder(model_name: str):
    """Cache cross-encoder reranker model."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)
