"""Session keys, upload cache, sample NDA, and the single document status line."""

from __future__ import annotations

import hashlib
import html
import os

import streamlit as st

from ai_doc.rag.index import SAMPLE_NDA_NAME, sample_nda_path
from page_copy import (
    _CLIENT_COPY,
    SAMPLE_DOCUMENT_TITLE,
    human_document_name,
    sample_document_line,
    sample_preload_error_copy,
    should_preload_sample,
)
from setup.session_keys import (
    APP_BOOT_ID,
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
    UPLOADED_PDF_BYTES,
    UPLOADED_PDF_HASH,
    UPLOADED_PDF_NAME,
    UPLOADER_KEY_VERSION,
    UPLOADER_WIDGET_HAD_FILE,
    USE_PAGE_SEPARATORS,
    VECTOR_STORE,
)

# Stable for the lifetime of the Streamlit process (survives reruns, changes on container restart).
_APP_BOOT_ID = str(os.getpid())
_STATUS_KINDS = frozenset({"empty", "reading", "ready", "answering", "error"})
_UPLOAD_CACHE_KEYS = (UPLOADED_PDF_BYTES, UPLOADED_PDF_NAME, UPLOADED_PDF_HASH)


def _on_new_browser_session() -> None:
    """Drop a stale upload when the browser session is new, so a ghost name is not ready."""
    if st.session_state.get(APP_BOOT_ID) == _APP_BOOT_ID:
        return
    st.session_state[APP_BOOT_ID] = _APP_BOOT_ID
    st.session_state.uploader_key_version = int(st.session_state.get(UPLOADER_KEY_VERSION, 0)) + 1
    for key in _UPLOAD_CACHE_KEYS:
        st.session_state.pop(key, None)
    st.session_state.last_processed_name = None
    st.session_state.last_processed_hash = None
    st.session_state.current_file = None
    st.session_state.vector_store = None
    st.session_state.chunks = None
    st.session_state.indexed_doc_stats = None
    st.session_state.bm25_state = None
    st.session_state.own_pdf_mode = False
    _set_doc_status("empty", _CLIENT_COPY["doc_empty"])


def _upload_in_flight(*, uploaded_file, resolved_upload: tuple[bytes, str] | None) -> bool:
    """True when we have file bytes but no searchable index yet."""
    if _document_is_indexed():
        return False
    return (
        resolved_upload is not None
        or uploaded_file is not None
        or bool(st.session_state.get(UPLOADED_PDF_BYTES))
    )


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
    st.session_state.indexed_doc_stats = {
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
    st.session_state.dev_index_logs = logs


def _clear_dev_index_logs() -> None:
    """Drop indexing notes when the document is cleared."""
    st.session_state.pop(DEV_INDEX_LOGS, None)


def _clear_cached_upload() -> None:
    """Drop persisted upload bytes when the document is cleared."""
    for key in _UPLOAD_CACHE_KEYS:
        st.session_state.pop(key, None)


def _cache_upload(file_bytes: bytes, file_name: str) -> str:
    """Keep the upload in session so a rerun does not lose the file buffer."""
    file_hash = hashlib.sha256(file_bytes).hexdigest()
    st.session_state.uploaded_pdf_bytes = file_bytes
    st.session_state.uploaded_pdf_name = file_name
    st.session_state.uploaded_pdf_hash = file_hash
    return file_hash


def mark_sample_preload_failed(reason: str | None = None) -> None:
    """Stop the first-paint spinner and remember a short retry banner."""
    copy = sample_preload_error_copy()
    _clear_cached_upload()
    st.session_state.sample_preload_failed = True
    _set_doc_status("error", reason or copy["error"])


def mark_upload_unreadable() -> None:
    """Drop a bad upload and leave Ask off until a valid document is ready.

    Clears the leftover index so answers cannot keep coming from the sample
    while an upload error is on screen. Offers the same Use sample NDA retry
    as a failed first-paint preload.
    """
    message = _CLIENT_COPY["pdf_unreadable"]
    _reset_document_state(bump_uploader_key=True)
    st.session_state.own_pdf_mode = True
    st.session_state.show_own_pdf = True
    st.session_state.sample_preload_failed = True
    st.session_state._uploader_widget_had_file = False
    _set_doc_status("error", message)


def retry_sample_nda() -> bool:
    """Clear the preload error and try the walkthrough NDA again."""
    st.session_state.sample_preload_failed = False
    return load_sample_nda()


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


def enforce_sample_only(*, upload_open: bool) -> None:
    """Drop a visitor PDF when uploads are off, so the sample NDA can load."""
    if upload_open:
        return
    st.session_state.own_pdf_mode = False
    st.session_state.show_own_pdf = False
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
    st.session_state.own_pdf_mode = False
    _cache_upload(path.read_bytes(), SAMPLE_NDA_NAME)
    _set_doc_status(
        "reading",
        _CLIENT_COPY["doc_reading"].format(
            name=SAMPLE_NDA_NAME,
            step=_CLIENT_COPY["progress_prepare"],
        ),
    )
    return True


def _resolve_upload(uploaded_file) -> tuple[bytes, str] | None:
    """Return file bytes and name from the widget or the session cache."""
    if uploaded_file is not None:
        return uploaded_file.getvalue(), uploaded_file.name
    cached_name = st.session_state.get(UPLOADED_PDF_NAME)
    cached_bytes = st.session_state.get(UPLOADED_PDF_BYTES)
    if cached_name and cached_bytes:
        return cached_bytes, cached_name
    return None


def _document_is_indexed() -> bool:
    """True once this session has a searchable index."""
    return st.session_state.vector_store is not None


def _chat_input_placeholder(
    *,
    uploaded_file,
    resolved_upload: tuple[bytes, str] | None,
) -> str:
    """Tell the visitor whether they can ask, or still need to wait."""
    if _document_is_indexed():
        return _CLIENT_COPY["chat_ready"]
    if _upload_in_flight(uploaded_file=uploaded_file, resolved_upload=resolved_upload):
        return _CLIENT_COPY["chat_indexing"]
    return _CLIENT_COPY["chat_waiting"]


def _chat_blocked_user_message(uploaded_file) -> str:
    """Explain why a question cannot run yet."""
    if _document_is_indexed():
        return ""
    if uploaded_file is not None or st.session_state.get(UPLOADED_PDF_BYTES):
        return _CLIENT_COPY["chat_blocked_indexing"]
    return _CLIENT_COPY["chat_blocked_empty"]


def _set_doc_status(kind: str, message: str) -> None:
    """Remember the single status line for this session."""
    st.session_state.doc_status = kind if kind in _STATUS_KINDS else "empty"
    st.session_state.doc_status_detail = message


def _reading_message(name: str, step: str) -> str:
    return _CLIENT_COPY["doc_reading"].format(name=human_document_name(name), step=step)


def _ready_message(name: str, pages: int | None = None) -> str:
    page_count = pages
    if page_count is None:
        stats = st.session_state.get(INDEXED_DOC_STATS) or {}
        page_count = int(stats.get("pages") or 0)
    if name == SAMPLE_NDA_NAME:
        return sample_document_line(page_count)
    pretty = human_document_name(name)
    if page_count:
        return _CLIENT_COPY["doc_ready_named"].format(name=pretty, pages=page_count)
    return pretty


def _derive_document_status(
    *,
    uploaded_file,
    resolved_upload: tuple[bytes, str] | None,
) -> tuple[str, str]:
    """Pick empty / reading / ready / answering / error from session + upload."""
    if st.session_state.get(DOC_STATUS) == "answering":
        return "answering", _CLIENT_COPY["doc_answering"]

    err = st.session_state.get(LAST_GENERATION_ERROR) or {}
    if err.get("user_reason"):
        return "error", str(err["user_reason"])
    if st.session_state.get(DOC_STATUS) == "error" and st.session_state.get(DOC_STATUS_DETAIL):
        return "error", st.session_state.doc_status_detail

    stats = st.session_state.get(INDEXED_DOC_STATS) or {}
    if _document_is_indexed():
        name = stats.get("file_name") or st.session_state.current_file or "Document"
        return "ready", _ready_message(name)

    if _upload_in_flight(uploaded_file=uploaded_file, resolved_upload=resolved_upload):
        name = (
            st.session_state.get(UPLOADED_PDF_NAME)
            or (resolved_upload[1] if resolved_upload else None)
            or (getattr(uploaded_file, "name", None))
            or "document"
        )
        step = st.session_state.get(DOC_STATUS_DETAIL)
        if st.session_state.get(DOC_STATUS) == "reading" and step:
            return "reading", step
        return "reading", _reading_message(name, _CLIENT_COPY["progress_prepare"])

    return "empty", _CLIENT_COPY["doc_empty"]


def paint_status(slot, kind: str, message: str) -> None:
    """Draw the one status pill and remember it.

    The sample document uses a card with its human title, never the filename.
    """
    _set_doc_status(kind, message)
    safe = html.escape(message)
    card = kind == "ready" and SAMPLE_DOCUMENT_TITLE in (message or "")
    classes = f"app-status app-status--{kind}"
    if card:
        classes += " app-doc-card"
    slot.markdown(
        f'<div class="{classes}" role="status">{safe}</div>',
        unsafe_allow_html=True,
    )


def _render_document_status(
    *,
    uploaded_file,
    resolved_upload: tuple[bytes, str] | None,
    slot=None,
):
    """Show one status line so the visitor knows when they can ask."""
    kind, message = _derive_document_status(
        uploaded_file=uploaded_file,
        resolved_upload=resolved_upload,
    )
    target = slot if slot is not None else st.empty()
    paint_status(target, kind, message)
    if kind == "ready" and st.session_state.developer_mode:
        stats = st.session_state.get(INDEXED_DOC_STATS) or {}
        pages = stats.get("pages", 0)
        parts = []
        if pages:
            parts.append(f"{pages} page{'s' if pages != 1 else ''}")
        if stats.get("chunks") is not None:
            parts.append(f"{stats['chunks']} chunks")
        if stats.get("header_split") is not None:
            parts.append(f"header split {'ON' if stats['header_split'] else 'OFF'}")
        if parts:
            st.caption(" · ".join(parts))
        dev_logs = st.session_state.get(DEV_INDEX_LOGS) or {}
        if dev_logs.get("chunks"):
            st.caption(dev_logs["chunks"])
        if dev_logs.get("faiss"):
            st.caption(dev_logs["faiss"])
    return target


def _reset_chat_state() -> None:
    """Clear question history while keeping the indexed document."""
    st.session_state.last_query = None
    st.session_state.last_retrieved_docs = []
    st.session_state.last_retrieval_mode = None
    st.session_state.last_raw_results = []
    st.session_state.last_context = ""
    st.session_state.last_answer = None
    st.session_state.last_retrieval_metrics = None
    st.session_state.last_generation_error = None
    st.session_state.last_response_timing = None
    st.session_state.messages = []


def _reset_document_state(*, bump_uploader_key: bool = False) -> None:
    """Clear the index, the cached upload, and the chat."""
    st.session_state.vector_store = None
    st.session_state.chunks = None
    st.session_state.current_file = None
    st.session_state.last_processed_name = None
    st.session_state.last_processed_hash = None
    st.session_state.bm25_state = None
    st.session_state.indexed_doc_stats = None
    st.session_state.last_generation_error = None
    st.session_state.sample_preload_failed = False
    _clear_dev_index_logs()
    _clear_cached_upload()
    _reset_chat_state()
    _set_doc_status("empty", _CLIENT_COPY["doc_empty"])
    if bump_uploader_key:
        st.session_state.uploader_key_version += 1


def _set_processed_document(file_name: str, file_hash: str) -> None:
    """Store which file is indexed and start a fresh chat."""
    st.session_state.last_processed_name = file_name
    st.session_state.last_processed_hash = file_hash
    st.session_state.current_file = file_name
    _reset_chat_state()


def _init_session_state(
    *,
    developer_mode: bool,
    dummy_generator_only: bool,
    retrieval_strategy_default: str,
    reranker_enabled_default: bool,
) -> None:
    """Create session keys once so later wiring can read them."""
    defaults = {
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
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
