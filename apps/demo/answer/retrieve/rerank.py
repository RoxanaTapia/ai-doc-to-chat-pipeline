"""Phase D, retrieve: stage 2 cross-encoder rerank."""

from __future__ import annotations

import time
from dataclasses import dataclass

import streamlit as st
from langchain_core.documents import Document

from ai_doc.rag.retrieve import FirstStageResult, RerankResult
from ai_doc.rag.retrieve import rerank as core_rerank
from setup.settings import DemoSettings
from shared.models import RetrievalKnobs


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


@st.cache_resource(show_spinner=False)
def cross_encoder(model_name: str):
    """Cache cross-encoder reranker model."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)
