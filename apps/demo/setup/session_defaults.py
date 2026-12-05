"""Phase A, setup: create every session key once so later phases can read it."""

from __future__ import annotations

import streamlit as st

from setup.session_keys import (
    ASK_BOX,
    ASK_PAINT_ID,
    BM25_STATE,
    CHUNKS,
    CURRENT_FILE,
    DEV_INDEX_LOGS,
    DEVELOPER_MODE,
    DOC_STATUS,
    DOC_STATUS_DETAIL,
    DUMMY_GENERATOR_ONLY,
    ENABLE_OCR,
    ENABLE_RERANKER,
    INDEXED_DOC_STATS,
    LAST_ANSWER,
    LAST_CONTEXT,
    LAST_GENERATION_ERROR,
    LAST_PROCESSED_HASH,
    LAST_PROCESSED_NAME,
    LAST_QUERY,
    LAST_RAW_RESULTS,
    LAST_RESPONSE_TIMING,
    LAST_RETRIEVAL_METRICS,
    LAST_RETRIEVAL_MODE,
    LAST_RETRIEVED_DOCS,
    MESSAGES,
    OPEN_PAGE_PREVIEW,
    OWN_PDF_MODE,
    RETRIEVAL_STRATEGY,
    SAMPLE_PRELOAD_FAILED,
    SHOW_OWN_PDF,
    UPLOADER_KEY_VERSION,
    UPLOADER_WIDGET_HAD_FILE,
    USE_PAGE_SEPARATORS,
    VECTOR_STORE,
)
from shared.page_copy import _CLIENT_COPY


def init_session_state(
    *,
    developer_mode: bool,
    dummy_generator_only: bool,
    retrieval_strategy_default: str,
    reranker_enabled_default: bool,
) -> None:
    """Create session keys once so later wiring can read them."""
    defaults = _session_defaults(
        developer_mode=developer_mode,
        dummy_generator_only=dummy_generator_only,
        retrieval_strategy_default=retrieval_strategy_default,
        reranker_enabled_default=reranker_enabled_default,
    )
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _session_defaults(
    *,
    developer_mode: bool,
    dummy_generator_only: bool,
    retrieval_strategy_default: str,
    reranker_enabled_default: bool,
) -> dict[str, object]:
    # One flat table of every key, so it stays longer than 40 lines on purpose.
    return {
        VECTOR_STORE: None,
        CHUNKS: None,
        CURRENT_FILE: None,
        LAST_PROCESSED_NAME: None,
        LAST_PROCESSED_HASH: None,
        UPLOADER_KEY_VERSION: 0,
        LAST_QUERY: None,
        LAST_RETRIEVED_DOCS: [],
        LAST_RETRIEVAL_MODE: None,
        LAST_RAW_RESULTS: [],
        LAST_CONTEXT: "",
        LAST_ANSWER: None,
        LAST_RETRIEVAL_METRICS: None,
        MESSAGES: [],
        DEVELOPER_MODE: developer_mode,
        ENABLE_OCR: True,
        USE_PAGE_SEPARATORS: True,
        DUMMY_GENERATOR_ONLY: dummy_generator_only,
        BM25_STATE: None,
        RETRIEVAL_STRATEGY: (
            retrieval_strategy_default
            if retrieval_strategy_default in {"semantic", "hybrid"}
            else "semantic"
        ),
        ENABLE_RERANKER: reranker_enabled_default if developer_mode else False,
        INDEXED_DOC_STATS: None,
        DEV_INDEX_LOGS: None,
        LAST_GENERATION_ERROR: None,
        LAST_RESPONSE_TIMING: None,
        UPLOADER_WIDGET_HAD_FILE: False,
        DOC_STATUS: "empty",
        DOC_STATUS_DETAIL: _CLIENT_COPY["doc_empty"],
        ASK_PAINT_ID: 0,
        ASK_BOX: "",
        OWN_PDF_MODE: False,
        SHOW_OWN_PDF: False,
        OPEN_PAGE_PREVIEW: None,
        SAMPLE_PRELOAD_FAILED: False,
    }
