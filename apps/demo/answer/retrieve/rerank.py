"""Phase D, retrieve: rerank candidates and trim to top-k."""

from __future__ import annotations

import time

import streamlit as st

from ai_doc.rag.retrieve import finalize_retrieval
from setup.settings import DemoSettings
from shared.models import Ranked, elapsed_ms


def rerank_and_trim(
    query: str,
    *,
    candidate_pool: Ranked,
    mode: str,
    enable_reranker: bool,
    settings: DemoSettings,
) -> tuple[Ranked, str, str | None, float]:
    """Rerank and trim candidates; return ranked docs plus rerank elapsed ms.

    Story: first-stage order is a draft; the cross-encoder reshapes it when on.
    Steps: optional predict, then finalize_retrieval's trim and routing.
    Downstream: the section filter and context assembly use this top-k.
    """

    def predict(pairs):
        return cross_encoder(settings.reranker_model_name).predict(pairs)

    rerank_predict = predict if enable_reranker else None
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
def cross_encoder(model_name: str):
    """Cache cross-encoder reranker model."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)
