"""Setup: every session key and its default, grouped by feature.

Widget keys that only name a button (``ask_submit``, ``own_pdf_toggle``) stay
next to their widget. ``ASK_BOX`` is listed because the script also writes it.
"""

from __future__ import annotations

import streamlit as st

from tour.copy.page_copy import CLIENT_COPY

# Document: index, status, and the sample.
VECTOR_STORE = "vector_store"
CHUNKS = "chunks"
BM25_STATE = "bm25_state"
CURRENT_FILE = "current_file"
LAST_PROCESSED_NAME = "last_processed_name"
LAST_PROCESSED_HASH = "last_processed_hash"
INDEXED_DOC_STATS = "indexed_doc_stats"
DEV_INDEX_LOGS = "dev_index_logs"
SAMPLE_PRELOAD_FAILED = "sample_preload_failed"
APP_BOOT_ID = "_app_boot_id"
DOC_STATUS = "doc_status"
DOC_STATUS_DETAIL = "doc_status_detail"


def _document_defaults() -> dict[str, object]:
    """Index, sample preload, and the empty document status."""
    return {
        VECTOR_STORE: None,
        CHUNKS: None,
        CURRENT_FILE: None,
        LAST_PROCESSED_NAME: None,
        LAST_PROCESSED_HASH: None,
        BM25_STATE: None,
        INDEXED_DOC_STATS: None,
        DEV_INDEX_LOGS: None,
        DOC_STATUS: "empty",
        DOC_STATUS_DETAIL: CLIENT_COPY["doc_empty"],
        SAMPLE_PRELOAD_FAILED: False,
    }


# Upload: the visitor PDF, the picker, and the size message.
UPLOADED_PDF_BYTES = "uploaded_pdf_bytes"
UPLOADED_PDF_NAME = "uploaded_pdf_name"
UPLOADED_PDF_HASH = "uploaded_pdf_hash"
UPLOADER_KEY_VERSION = "uploader_key_version"
UPLOADER_WIDGET_HAD_FILE = "_uploader_widget_had_file"
UPLOAD_LIMIT_MESSAGE = "upload_limit_message"
OWN_PDF_MODE = "own_pdf_mode"
SHOW_OWN_PDF = "show_own_pdf"


def _upload_defaults() -> dict[str, object]:
    """Picker version and the own-PDF flags. Cached bytes stay unset until a file arrives."""
    return {
        UPLOADER_KEY_VERSION: 0,
        UPLOADER_WIDGET_HAD_FILE: False,
        OWN_PDF_MODE: False,
        SHOW_OWN_PDF: False,
    }


# Presentation mode and developer toggles.
DEVELOPER_MODE = "developer_mode"
ENABLE_OCR = "enable_ocr"
USE_PAGE_SEPARATORS = "use_page_separators"
DUMMY_GENERATOR_ONLY = "dummy_generator_only"
RETRIEVAL_STRATEGY = "retrieval_strategy"
ENABLE_RERANKER = "enable_reranker"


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


# Chat transcript, ask queue, and card painting.
MESSAGES = "messages"
ASK_BOX = "ask_box"
ASK_PAINT_ID = "ask_paint_id"
CLEAR_ASK_BOX = "_clear_ask_box"
QUEUED_QUESTION = "queued_question"
ASK_INFLIGHT = "_ask_inflight"
LAST_QUEUED_QUESTION = "_last_queued_question"
EMPTY_ASK_HINT = "empty_ask_hint"
CHAT_TIP_CLOSED = "chat_tip_closed"
OPEN_PAGE_PREVIEW = "open_page_preview"
PAGE_CHECKED = "page_checked"


def _chat_defaults() -> dict[str, object]:
    """Transcript, ask box, and the open page preview."""
    return {
        MESSAGES: [],
        ASK_PAINT_ID: 0,
        ASK_BOX: "",
        OPEN_PAGE_PREVIEW: None,
    }


# Tour step, furthest point, and Your turn floor.
DEMO_STEP = "demo_step"
DEMO_FURTHEST = "demo_furthest"
DEMO_ADVANCE = "demo_advance"
YOUR_TURN_FLOOR = "your_turn_floor"
DEMO_FINISHED = "demo_finished"
BENEFITS_PLAYED = "benefits_played"

# Cited page and highlight.
HIGHLIGHT_CLEARED = "highlight_cleared"
CITED_PAGE_NUMBER = "cited_page_number"
CITED_PAGE_QUOTE = "cited_page_quote"
CITED_PAGE_ANSWER = "cited_page_answer"
# The document chip opens this preview. Source badges use other ids.
SAMPLE_PAGE_PREVIEW = "sample-doc:1"

# The last look-up, kept for developer panels and the error banner.
LAST_RETRIEVAL_MODE = "last_retrieval_mode"
LAST_RETRIEVAL_METRICS = "last_retrieval_metrics"
LAST_GENERATION_ERROR = "last_generation_error"


def _lookup_defaults() -> dict[str, object]:
    """The last look-up, kept for developer panels and the error banner."""
    return {
        LAST_RETRIEVAL_MODE: None,
        LAST_RETRIEVAL_METRICS: None,
        LAST_GENERATION_ERROR: None,
    }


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
    Downstream: later folders read these keys without creating them again.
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
    defaults.update(_upload_defaults())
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


__all__ = [
    "APP_BOOT_ID",
    "ASK_BOX",
    "ASK_INFLIGHT",
    "ASK_PAINT_ID",
    "BM25_STATE",
    "CHUNKS",
    "CLEAR_ASK_BOX",
    "CURRENT_FILE",
    "DEVELOPER_MODE",
    "DEV_INDEX_LOGS",
    "DOC_STATUS",
    "DOC_STATUS_DETAIL",
    "DUMMY_GENERATOR_ONLY",
    "ENABLE_OCR",
    "ENABLE_RERANKER",
    "INDEXED_DOC_STATS",
    "LAST_GENERATION_ERROR",
    "LAST_PROCESSED_HASH",
    "LAST_PROCESSED_NAME",
    "LAST_QUEUED_QUESTION",
    "LAST_RETRIEVAL_METRICS",
    "LAST_RETRIEVAL_MODE",
    "MESSAGES",
    "OPEN_PAGE_PREVIEW",
    "PAGE_CHECKED",
    "EMPTY_ASK_HINT",
    "DEMO_STEP",
    "DEMO_FURTHEST",
    "DEMO_ADVANCE",
    "HIGHLIGHT_CLEARED",
    "CITED_PAGE_NUMBER",
    "CITED_PAGE_QUOTE",
    "CITED_PAGE_ANSWER",
    "BENEFITS_PLAYED",
    "CHAT_TIP_CLOSED",
    "OWN_PDF_MODE",
    "QUEUED_QUESTION",
    "RETRIEVAL_STRATEGY",
    "SAMPLE_PAGE_PREVIEW",
    "SAMPLE_PRELOAD_FAILED",
    "SHOW_OWN_PDF",
    "UPLOADED_PDF_BYTES",
    "UPLOADED_PDF_HASH",
    "UPLOADED_PDF_NAME",
    "UPLOADER_KEY_VERSION",
    "UPLOADER_WIDGET_HAD_FILE",
    "UPLOAD_LIMIT_MESSAGE",
    "USE_PAGE_SEPARATORS",
    "VECTOR_STORE",
    "init_session_state",
]
