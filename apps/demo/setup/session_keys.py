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
PAGE_CHECKED = "page_checked"
EMPTY_ASK_HINT = "empty_ask_hint"
DEMO_STEP = "demo_step"
DEMO_FURTHEST = "demo_furthest"
DEMO_ADVANCE = "demo_advance"
YOUR_TURN_FLOOR = "your_turn_floor"
DEMO_FINISHED = "demo_finished"
HIGHLIGHT_CLEARED = "highlight_cleared"
CITED_PAGE_NUMBER = "cited_page_number"
CITED_PAGE_QUOTE = "cited_page_quote"
CITED_PAGE_ANSWER = "cited_page_answer"
BENEFITS_PLAYED = "benefits_played"
CHAT_TIP_CLOSED = "chat_tip_closed"
# The document chip opens this preview. Source badges use other ids.
SAMPLE_PAGE_PREVIEW = "sample-doc:1"

# The last look-up, kept for developer panels and the error banner.
LAST_RETRIEVAL_MODE = "last_retrieval_mode"
LAST_RETRIEVAL_METRICS = "last_retrieval_metrics"
LAST_GENERATION_ERROR = "last_generation_error"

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
]
