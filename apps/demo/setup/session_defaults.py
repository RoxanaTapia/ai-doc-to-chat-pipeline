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
    LAST_GENERATION_ERROR,
    LAST_PROCESSED_HASH,
    LAST_PROCESSED_NAME,
    LAST_RETRIEVAL_METRICS,
    LAST_RETRIEVAL_MODE,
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
from shared.page_copy import CLIENT_COPY


def init_session_state(
    *,
    developer_mode: bool,
    dummy_generator_only: bool,
    retrieval_strategy_default: str,
    reranker_enabled_default: bool,
) -> None:
    """Create session keys once so later wiring can read them.

    Story: a new visit starts with empty document, chat, and tour keys.
    Steps: build the default table, then write only the keys that are missing.
    Downstream: later phases read these keys without creating them again.
    """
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
    """Every key this visit starts with. Same names and values as before."""
    defaults: dict[str, object] = {}
    defaults.update(_document_defaults())
    defaults.update(
        _presentation_defaults(
            developer_mode=developer_mode,
            dummy_generator_only=dummy_generator_only,
            retrieval_strategy_default=retrieval_strategy_default,
            reranker_enabled_default=reranker_enabled_default,
        )
    )
    defaults.update(_chat_defaults())
    defaults.update(_lookup_defaults())
    return defaults


def _document_defaults() -> dict[str, object]:
    """Upload cache, index, and the empty document status."""
    return {
        VECTOR_STORE: None,
        CHUNKS: None,
        CURRENT_FILE: None,
        LAST_PROCESSED_NAME: None,
        LAST_PROCESSED_HASH: None,
        UPLOADER_KEY_VERSION: 0,
        BM25_STATE: None,
        INDEXED_DOC_STATS: None,
        DEV_INDEX_LOGS: None,
        UPLOADER_WIDGET_HAD_FILE: False,
        DOC_STATUS: "empty",
        DOC_STATUS_DETAIL: CLIENT_COPY["doc_empty"],
        OWN_PDF_MODE: False,
        SHOW_OWN_PDF: False,
        SAMPLE_PRELOAD_FAILED: False,
    }


def _presentation_defaults(
    *,
    developer_mode: bool,
    dummy_generator_only: bool,
    retrieval_strategy_default: str,
    reranker_enabled_default: bool,
) -> dict[str, object]:
    """Mode, OCR, retrieval strategy, and the reranker."""
    strategy = (
        retrieval_strategy_default
        if retrieval_strategy_default in {"semantic", "hybrid"}
        else "semantic"
    )
    return {
        DEVELOPER_MODE: developer_mode,
        ENABLE_OCR: True,
        USE_PAGE_SEPARATORS: True,
        DUMMY_GENERATOR_ONLY: dummy_generator_only,
        RETRIEVAL_STRATEGY: strategy,
        ENABLE_RERANKER: reranker_enabled_default if developer_mode else False,
    }


def _chat_defaults() -> dict[str, object]:
    """Transcript, ask box, and the open page preview."""
    return {
        MESSAGES: [],
        ASK_PAINT_ID: 0,
        ASK_BOX: "",
        OPEN_PAGE_PREVIEW: None,
    }


def _lookup_defaults() -> dict[str, object]:
    """The last look-up, kept for developer panels and the error banner."""
    return {
        LAST_RETRIEVAL_MODE: None,
        LAST_RETRIEVAL_METRICS: None,
        LAST_GENERATION_ERROR: None,
    }
