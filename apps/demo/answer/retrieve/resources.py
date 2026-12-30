"""Phase D, retrieve: what retrieve loads or caches once."""

from __future__ import annotations

import streamlit as st

from ai_doc.rag.index.bm25 import build_bm25_index
from ai_doc.rag.retrieve import SearchIndexes
from setup.session_keys import (
    BM25_STATE,
    CHUNKS,
    ENABLE_RERANKER,
    RETRIEVAL_STRATEGY,
    USE_PAGE_SEPARATORS,
    VECTOR_STORE,
)
from setup.settings import DemoSettings
from shared.models import RetrievalKnobs


def read_retrieval_knobs(settings: DemoSettings) -> RetrievalKnobs:
    """Session knobs and indexes the search needs, read once at the start.

    Story: strategy, FAISS, chunks, BM25, and reranker flags for one look-up.
    Steps: read the session, ensure BM25, pack the knobs.
    Downstream: ``retrieve_chunks`` passes these into ``engine.retrieve``.
    """
    enable_reranker = st.session_state[ENABLE_RERANKER]
    config = settings.search.retrieval_config
    candidate_limit = max(config.top_k, config.reranker_top_n) if enable_reranker else config.top_k
    chunks = st.session_state[CHUNKS] or []
    bm25_index, bm25_warning = cached_bm25_index()
    indexes = SearchIndexes(
        faiss=st.session_state[VECTOR_STORE],
        bm25=bm25_index,
        bm25_warning=bm25_warning,
        chunks=chunks,
    )
    return RetrievalKnobs(
        strategy=st.session_state[RETRIEVAL_STRATEGY],
        indexes=indexes,
        candidate_limit=candidate_limit,
        enable_reranker=enable_reranker,
        use_page_separators=bool(st.session_state[USE_PAGE_SEPARATORS]),
    )


def cached_bm25_index() -> tuple[object | None, str | None]:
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


@st.cache_resource(show_spinner=False)
def cross_encoder(model_name: str):
    """Cache cross-encoder reranker model."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)
