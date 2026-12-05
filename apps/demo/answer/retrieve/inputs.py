"""Phase D, retrieve: read the session knobs and BM25 index for one look-up."""

from __future__ import annotations

import streamlit as st

from ai_doc.rag.index import build_bm25_index
from setup.session_keys import (
    BM25_STATE,
    CHUNKS,
    DUMMY_GENERATOR_ONLY,
    ENABLE_RERANKER,
    RETRIEVAL_STRATEGY,
    USE_PAGE_SEPARATORS,
    VECTOR_STORE,
)
from setup.settings import DemoSettings
from shared.models import RetrievalInputs


def retrieval_inputs(settings: DemoSettings) -> RetrievalInputs:
    """Session knobs and indexes the look-up needs, read once at the start."""
    enable_reranker = st.session_state[ENABLE_RERANKER]
    config = settings.retrieval_config
    candidate_limit = max(config.top_k, config.reranker_top_n) if enable_reranker else config.top_k
    bm25_index, bm25_warning = ensure_bm25_index()
    return RetrievalInputs(
        strategy=st.session_state[RETRIEVAL_STRATEGY],
        vector_store=st.session_state[VECTOR_STORE],
        chunks=st.session_state[CHUNKS] or [],
        bm25_index=bm25_index,
        bm25_warning=bm25_warning,
        candidate_limit=candidate_limit,
        enable_reranker=enable_reranker,
        use_page_separators=bool(st.session_state[USE_PAGE_SEPARATORS]),
        dummy_mode=bool(st.session_state[DUMMY_GENERATOR_ONLY]),
    )


def ensure_bm25_index() -> tuple[object | None, str | None]:
    """Build and cache BM25 index for the current chunk set."""
    chunks = st.session_state[CHUNKS] or []
    if st.session_state.get(BM25_STATE) is not None:
        state = st.session_state[BM25_STATE]
        if state.get("chunk_count") == len(chunks):
            return state.get("index"), None
    index, warning = build_bm25_index(chunks)
    if index is not None:
        st.session_state[BM25_STATE] = {"index": index, "chunk_count": len(chunks)}
    return index, warning
