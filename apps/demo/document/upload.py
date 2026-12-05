"""Phase B, document: the upload cache, the sample NDA, and the document resets."""

from __future__ import annotations

import hashlib
import os

import streamlit as st

from ai_doc.rag.index import SAMPLE_NDA_NAME, sample_nda_path
from document.status import _document_is_indexed, _set_doc_status
from setup.session_keys import (
    APP_BOOT_ID,
    BM25_STATE,
    CHUNKS,
    CURRENT_FILE,
    DEV_INDEX_LOGS,
    DOC_STATUS_DETAIL,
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
    OWN_PDF_MODE,
    SAMPLE_PRELOAD_FAILED,
    SHOW_OWN_PDF,
    UPLOADED_PDF_BYTES,
    UPLOADED_PDF_HASH,
    UPLOADED_PDF_NAME,
    UPLOADER_KEY_VERSION,
    UPLOADER_WIDGET_HAD_FILE,
    VECTOR_STORE,
)
from shared.page_copy import _CLIENT_COPY, sample_preload_error_copy, should_preload_sample

# Stable for the lifetime of the Streamlit process (survives reruns, changes on container restart).
_APP_BOOT_ID = str(os.getpid())
_UPLOAD_CACHE_KEYS = (UPLOADED_PDF_BYTES, UPLOADED_PDF_NAME, UPLOADED_PDF_HASH)


def _on_new_browser_session() -> None:
    """Drop a stale upload when the browser session is new, so a ghost name is not ready."""
    if st.session_state.get(APP_BOOT_ID) == _APP_BOOT_ID:
        return
    st.session_state[APP_BOOT_ID] = _APP_BOOT_ID
    st.session_state[UPLOADER_KEY_VERSION] = int(st.session_state.get(UPLOADER_KEY_VERSION, 0)) + 1
    for key in _UPLOAD_CACHE_KEYS:
        st.session_state.pop(key, None)
    st.session_state[LAST_PROCESSED_NAME] = None
    st.session_state[LAST_PROCESSED_HASH] = None
    st.session_state[CURRENT_FILE] = None
    st.session_state[VECTOR_STORE] = None
    st.session_state[CHUNKS] = None
    st.session_state[INDEXED_DOC_STATS] = None
    st.session_state[BM25_STATE] = None
    st.session_state[OWN_PDF_MODE] = False
    _set_doc_status("empty", _CLIENT_COPY["doc_empty"])


def enforce_sample_only(*, upload_open: bool) -> None:
    """Drop a visitor PDF when uploads are off, so the sample NDA can load."""
    if upload_open:
        return
    st.session_state[OWN_PDF_MODE] = False
    st.session_state[SHOW_OWN_PDF] = False
    name = st.session_state.get(UPLOADED_PDF_NAME) or st.session_state.get(CURRENT_FILE)
    if name and name != SAMPLE_NDA_NAME:
        _reset_document_state(bump_uploader_key=True)


def preload_sample_nda() -> bool:
    """Load the walkthrough NDA on first paint when the visitor has not uploaded."""
    if st.session_state.get(SAMPLE_PRELOAD_FAILED):
        return False
    own_pdf_mode = bool(st.session_state.get(OWN_PDF_MODE))
    has_upload = bool(st.session_state.get(UPLOADED_PDF_BYTES)) or bool(
        st.session_state.get(CURRENT_FILE)
    )
    if not should_preload_sample(
        own_pdf_mode=own_pdf_mode,
        has_upload=has_upload,
        is_indexed=_document_is_indexed(),
    ):
        return False
    return load_sample_nda()


def load_sample_nda() -> bool:
    """Cache the walkthrough NDA so indexing starts without a widget upload."""
    path = sample_nda_path()
    if not path.is_file():
        _set_doc_status("error", _CLIENT_COPY["sample_missing"])
        return False
    _reset_document_state(bump_uploader_key=True)
    st.session_state[OWN_PDF_MODE] = False
    _cache_upload(path.read_bytes(), SAMPLE_NDA_NAME)
    _set_doc_status(
        "reading",
        _CLIENT_COPY["doc_reading"].format(
            name=SAMPLE_NDA_NAME,
            step=_CLIENT_COPY["progress_prepare"],
        ),
    )
    return True


def render_sample_preload_error() -> None:
    """Short error plus a Use sample NDA retry when first-paint indexing fails."""
    if not st.session_state.get(SAMPLE_PRELOAD_FAILED):
        return
    copy = sample_preload_error_copy()
    detail = st.session_state.get(DOC_STATUS_DETAIL) or copy["error"]
    st.error(detail)
    if st.button(copy["retry"], key="retry_sample_nda"):
        if retry_sample_nda():
            st.rerun()


def retry_sample_nda() -> bool:
    """Clear the preload error and try the walkthrough NDA again."""
    st.session_state[SAMPLE_PRELOAD_FAILED] = False
    return load_sample_nda()


def mark_sample_preload_failed(reason: str | None = None) -> None:
    """Stop the first-paint spinner and remember a short retry banner."""
    copy = sample_preload_error_copy()
    _clear_cached_upload()
    st.session_state[SAMPLE_PRELOAD_FAILED] = True
    _set_doc_status("error", reason or copy["error"])


def mark_upload_unreadable() -> None:
    """Drop a bad upload and leave Ask off until a valid document is ready.

    Clears the leftover index so answers cannot keep coming from the sample
    while an upload error is on screen. Offers the same Use sample NDA retry
    as a failed first-paint preload.
    """
    message = _CLIENT_COPY["pdf_unreadable"]
    _reset_document_state(bump_uploader_key=True)
    st.session_state[OWN_PDF_MODE] = True
    st.session_state[SHOW_OWN_PDF] = True
    st.session_state[SAMPLE_PRELOAD_FAILED] = True
    st.session_state[UPLOADER_WIDGET_HAD_FILE] = False
    _set_doc_status("error", message)


def _resolve_upload(uploaded_file) -> tuple[bytes, str] | None:
    """Return file bytes and name from the widget or the session cache."""
    if uploaded_file is not None:
        return uploaded_file.getvalue(), uploaded_file.name
    cached_name = st.session_state.get(UPLOADED_PDF_NAME)
    cached_bytes = st.session_state.get(UPLOADED_PDF_BYTES)
    if cached_name and cached_bytes:
        return cached_bytes, cached_name
    return None


def _cache_upload(file_bytes: bytes, file_name: str) -> str:
    """Keep the upload in session so a rerun does not lose the file buffer."""
    file_hash = hashlib.sha256(file_bytes).hexdigest()
    st.session_state[UPLOADED_PDF_BYTES] = file_bytes
    st.session_state[UPLOADED_PDF_NAME] = file_name
    st.session_state[UPLOADED_PDF_HASH] = file_hash
    return file_hash


def _set_processed_document(file_name: str, file_hash: str) -> None:
    """Store which file is indexed and start a fresh chat."""
    st.session_state[LAST_PROCESSED_NAME] = file_name
    st.session_state[LAST_PROCESSED_HASH] = file_hash
    st.session_state[CURRENT_FILE] = file_name
    _reset_chat_state()


def _set_indexed_doc_stats(
    *,
    file_name: str,
    pages: int,
    chars: int,
    reused_index: bool,
    header_split: bool,
    chunks: int | None = None,
    text_pages: int | None = None,
    blank_pages: int | None = None,
) -> None:
    """Remember page counts for the ready line and the refusal footnote."""
    st.session_state[INDEXED_DOC_STATS] = {
        "file_name": file_name,
        "pages": pages,
        "chars": chars,
        "reused_index": reused_index,
        "chunks": chunks,
        "header_split": header_split,
        "text_pages": pages if text_pages is None else text_pages,
        "blank_pages": 0 if blank_pages is None else blank_pages,
    }


def _set_dev_index_logs(
    *,
    chunks_msg: str | None = None,
    faiss_msg: str | None = None,
) -> None:
    """Keep indexing notes in session so they render above chat, not mid-turn."""
    logs = dict(st.session_state.get(DEV_INDEX_LOGS) or {})
    if chunks_msg is not None:
        logs["chunks"] = chunks_msg
    if faiss_msg is not None:
        logs["faiss"] = faiss_msg
    st.session_state[DEV_INDEX_LOGS] = logs


def _reset_document_state(*, bump_uploader_key: bool = False) -> None:
    """Clear the index, the cached upload, and the chat."""
    st.session_state[VECTOR_STORE] = None
    st.session_state[CHUNKS] = None
    st.session_state[CURRENT_FILE] = None
    st.session_state[LAST_PROCESSED_NAME] = None
    st.session_state[LAST_PROCESSED_HASH] = None
    st.session_state[BM25_STATE] = None
    st.session_state[INDEXED_DOC_STATS] = None
    st.session_state[LAST_GENERATION_ERROR] = None
    st.session_state[SAMPLE_PRELOAD_FAILED] = False
    _clear_dev_index_logs()
    _clear_cached_upload()
    _reset_chat_state()
    _set_doc_status("empty", _CLIENT_COPY["doc_empty"])
    if bump_uploader_key:
        st.session_state[UPLOADER_KEY_VERSION] += 1


def _reset_chat_state() -> None:
    """Clear question history while keeping the indexed document."""
    st.session_state[LAST_QUERY] = None
    st.session_state[LAST_RETRIEVED_DOCS] = []
    st.session_state[LAST_RETRIEVAL_MODE] = None
    st.session_state[LAST_RAW_RESULTS] = []
    st.session_state[LAST_CONTEXT] = ""
    st.session_state[LAST_ANSWER] = None
    st.session_state[LAST_RETRIEVAL_METRICS] = None
    st.session_state[LAST_GENERATION_ERROR] = None
    st.session_state[LAST_RESPONSE_TIMING] = None
    st.session_state[MESSAGES] = []


def _clear_dev_index_logs() -> None:
    """Drop indexing notes when the document is cleared."""
    st.session_state.pop(DEV_INDEX_LOGS, None)


def _clear_cached_upload() -> None:
    """Drop persisted upload bytes when the document is cleared."""
    for key in _UPLOAD_CACHE_KEYS:
        st.session_state.pop(key, None)
