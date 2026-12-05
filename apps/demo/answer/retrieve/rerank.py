"""Phase D, retrieve: rerank candidates and trim to top-k."""

from __future__ import annotations

import time

import streamlit as st

from ai_doc.rag.retrieve import FirstStageResult, finalize_retrieval
from setup.settings import DemoSettings
from shared.models import Ranking, RetrievalKnobs, elapsed_ms


def rerank_and_trim(
    question: str,
    candidates: FirstStageResult,
    *,
    knobs: RetrievalKnobs,
    settings: DemoSettings,
) -> Ranking:
    """Rerank and trim first-stage candidates to the top k.

    Story: first-stage order is a draft; the cross-encoder reshapes it when on.
    Steps: optional predict, finalize_retrieval, then tag similarity scores.
    Downstream: the section filter and context assembly use this Ranking.
    """

    def predict(pairs):
        return cross_encoder(settings.reranker_model_name).predict(pairs)

    enable_reranker = knobs.enable_reranker
    rerank_predict = predict if enable_reranker else None
    rerank_start = time.perf_counter() if rerank_predict is not None else None
    result = finalize_retrieval(
        question,
        candidate_pool=candidates.ranked,
        mode=candidates.mode,
        enable_reranker=enable_reranker,
        rerank_predict=rerank_predict,
        config=settings.retrieval_config,
    )
    rerank_ms = elapsed_ms(rerank_start) if rerank_start is not None else 0.0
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
