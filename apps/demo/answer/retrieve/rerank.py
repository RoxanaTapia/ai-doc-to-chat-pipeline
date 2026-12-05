"""Phase D, retrieve: rerank, then keep top k."""

from __future__ import annotations

import streamlit as st

from ai_doc.rag.retrieve import FirstStageResult, RerankResult
from ai_doc.rag.retrieve import keep_top_k as core_keep_top_k
from ai_doc.rag.retrieve import rerank as core_rerank
from setup.settings import DemoSettings
from shared.models import Ranking, RetrievalKnobs


def rerank(
    question: str,
    candidates: FirstStageResult,
    *,
    knobs: RetrievalKnobs,
    settings: DemoSettings,
) -> RerankResult:
    """Rerank: the cross-encoder re-sorts candidates when it is on.

    Story: first-stage order is a draft; the cross-encoder reshapes it when on.
    Steps: optional predict via the core ``rerank`` pass.
    Downstream: ``keep_top_k`` cuts and diversifies this pool.
    """

    def predict(pairs):
        return cross_encoder(settings.reranker_model_name).predict(pairs)

    enable_reranker = knobs.enable_reranker
    rerank_predict = predict if enable_reranker else None
    return core_rerank(
        question,
        candidate_pool=candidates.ranked,
        mode=candidates.mode,
        enable_reranker=enable_reranker,
        rerank_predict=rerank_predict,
        config=settings.retrieval_config,
    )


def keep_top_k(
    question: str,
    reranked: RerankResult,
    *,
    first_stage_warning: str | None,
    settings: DemoSettings,
) -> Ranking:
    """Keep top k: section-aware boost or plain cut, page cap, then dedupe.

    Story: after rerank, trim and diversify so the model sees a tight context.
    Steps: core ``keep_top_k``, then tag each chunk with its similarity score.
    Downstream: the section filter and context assembly use this Ranking.
    ``rerank_ms`` is filled by the caller after this returns, so the timer can
    cover rerank and keep top k together.
    """
    result = core_keep_top_k(
        question,
        pool=reranked.ranked,
        mode=reranked.mode,
        reranker_warning=reranked.warning,
        config=settings.retrieval_config,
    )
    chunks = result.ranked
    for doc, score in chunks:
        doc.metadata["similarity"] = score
    return Ranking(
        chunks=chunks,
        mode=result.mode,
        warning=result.warning or first_stage_warning,
        rerank_ms=0.0,
    )


@st.cache_resource(show_spinner=False)
def cross_encoder(model_name: str):
    """Cache cross-encoder reranker model."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)
