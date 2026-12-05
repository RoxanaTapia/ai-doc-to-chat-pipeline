"""Phase A, setup: every ``st.session_state`` key the demo reads or writes, in one place.

Widget keys that only name a button (``ask_submit``, ``own_pdf_toggle``) stay
next to their widget. ``ASK_BOX`` is listed because the script also writes it.
"""

from __future__ import annotations

# Document, upload cache, and index.
VECTOR_STORE = "vector_store"
CHUNKS = "chunks"
BM25_STATE = "bm25_state"
CURRENT_FILE = "current_file"
LAST_PROCESSED_NAME = "last_processed_name"
LAST_PROCESSED_HASH = "last_processed_hash"
INDEXED_DOC_STATS = "indexed_doc_stats"
DEV_INDEX_LOGS = "dev_index_logs"
UPLOADED_PDF_BYTES = "uploaded_pdf_bytes"
UPLOADED_PDF_NAME = "uploaded_pdf_name"
UPLOADED_PDF_HASH = "uploaded_pdf_hash"
UPLOADER_KEY_VERSION = "uploader_key_version"
UPLOADER_WIDGET_HAD_FILE = "_uploader_widget_had_file"
UPLOAD_LIMIT_MESSAGE = "upload_limit_message"
OWN_PDF_MODE = "own_pdf_mode"
SHOW_OWN_PDF = "show_own_pdf"
SAMPLE_PRELOAD_FAILED = "sample_preload_failed"
APP_BOOT_ID = "_app_boot_id"
DOC_STATUS = "doc_status"
DOC_STATUS_DETAIL = "doc_status_detail"

# Presentation mode and developer toggles.
DEVELOPER_MODE = "developer_mode"
ENABLE_OCR = "enable_ocr"
USE_PAGE_SEPARATORS = "use_page_separators"
DUMMY_GENERATOR_ONLY = "dummy_generator_only"
RETRIEVAL_STRATEGY = "retrieval_strategy"
ENABLE_RERANKER = "enable_reranker"

# Chat transcript, ask queue, and card painting.
MESSAGES = "messages"
ASK_BOX = "ask_box"
ASK_PAINT_ID = "ask_paint_id"
CLEAR_ASK_BOX = "_clear_ask_box"
QUEUED_QUESTION = "queued_question"
ASK_INFLIGHT = "_ask_inflight"
LAST_QUEUED_QUESTION = "_last_queued_question"
ASK_SHELL_EMITTED = "_ask_shell_emitted"
ANSWER_HISTORY_CLEARED = "_answer_history_cleared"
OPEN_PAGE_PREVIEW = "open_page_preview"

# The last look-up, kept for developer panels and the status line.
LAST_QUERY = "last_query"
LAST_RETRIEVED_DOCS = "last_retrieved_docs"
LAST_RETRIEVAL_MODE = "last_retrieval_mode"
LAST_RAW_RESULTS = "last_raw_results"
LAST_CONTEXT = "last_context"
LAST_ANSWER = "last_answer"
LAST_RETRIEVAL_METRICS = "last_retrieval_metrics"
LAST_GENERATION_ERROR = "last_generation_error"
LAST_RESPONSE_TIMING = "last_response_timing"

__all__ = [
    "ANSWER_HISTORY_CLEARED",
    "APP_BOOT_ID",
    "ASK_BOX",
    "ASK_INFLIGHT",
    "ASK_PAINT_ID",
    "ASK_SHELL_EMITTED",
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
    "LAST_ANSWER",
    "LAST_CONTEXT",
    "LAST_GENERATION_ERROR",
    "LAST_PROCESSED_HASH",
    "LAST_PROCESSED_NAME",
    "LAST_QUERY",
    "LAST_QUEUED_QUESTION",
    "LAST_RAW_RESULTS",
    "LAST_RESPONSE_TIMING",
    "LAST_RETRIEVAL_METRICS",
    "LAST_RETRIEVAL_MODE",
    "LAST_RETRIEVED_DOCS",
    "MESSAGES",
    "OPEN_PAGE_PREVIEW",
    "OWN_PDF_MODE",
    "QUEUED_QUESTION",
    "RETRIEVAL_STRATEGY",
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
]
