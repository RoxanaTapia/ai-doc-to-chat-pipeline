"""Document: take an upload, keep it in session, and reset when it goes.

The picker, the size cap message, a removed file, and a new browser session
all live here. Sample load and indexing call the cache and the resets.
"""

from __future__ import annotations

import hashlib
import os

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from document.status import document_is_indexed, set_doc_status
from document.upload_limits import upload_exceeds_cap, upload_limit_label
from setup.session import (
    APP_BOOT_ID,
    BM25_STATE,
    CHUNKS,
    CURRENT_FILE,
    INDEXED_DOC_STATS,
    LAST_GENERATION_ERROR,
    LAST_PROCESSED_HASH,
    LAST_PROCESSED_NAME,
    LAST_RETRIEVAL_MODE,
    MESSAGES,
    OWN_PDF_MODE,
    SAMPLE_PRELOAD_FAILED,
    SHOW_OWN_PDF,
    UPLOAD_LIMIT_MESSAGE,
    UPLOADED_PDF_BYTES,
    UPLOADED_PDF_HASH,
    UPLOADED_PDF_NAME,
    UPLOADER_KEY_VERSION,
    UPLOADER_WIDGET_HAD_FILE,
    VECTOR_STORE,
)
from tour.copy.page_copy import CLIENT_COPY

# Stable for the lifetime of the Streamlit process (survives reruns, changes on container restart).
_APP_BOOT_ID = str(os.getpid())
_UPLOAD_CACHE_KEYS = (UPLOADED_PDF_BYTES, UPLOADED_PDF_NAME, UPLOADED_PDF_HASH)


def on_new_browser_session() -> None:
    """Drop a stale upload when the browser session is new, so a ghost name is not ready.

    Story: a new browser must not inherit the last visitor's file name.
    Steps: skip a rerun of this process, otherwise clear the upload and the index.
    Downstream: the sample can preload on the next paint.
    """
    # Step 1: a rerun of this process keeps the current session.
    if st.session_state.get(APP_BOOT_ID) == _APP_BOOT_ID:
        return
    # Step 2: a new process boot clears the leftover upload and index.
    st.session_state[APP_BOOT_ID] = _APP_BOOT_ID
    st.session_state[UPLOADER_KEY_VERSION] = int(st.session_state.get(UPLOADER_KEY_VERSION, 0)) + 1
    clear_cached_upload()
    st.session_state[LAST_PROCESSED_NAME] = None
    st.session_state[LAST_PROCESSED_HASH] = None
    st.session_state[CURRENT_FILE] = None
    st.session_state[VECTOR_STORE] = None
    st.session_state[CHUNKS] = None
    st.session_state[INDEXED_DOC_STATS] = None
    st.session_state[BM25_STATE] = None
    st.session_state[OWN_PDF_MODE] = False
    set_doc_status("empty", CLIENT_COPY["doc_empty"])


def paint_document_header(*, upload_open: bool) -> DeltaGenerator:
    """The document card, and the own-PDF toggle when uploads are open.

    Story: the sample is a flat card. Privacy lives in the footer.
    Steps: mark the row, then the status slot, then the operator toggle.
    Downstream: the status slot is where the card or the busy line paints.
    """
    st.markdown('<div class="app-toolbar-mark" aria-hidden="true"></div>', unsafe_allow_html=True)
    # Step 1: the card uses the full column. Operators also get the upload link.
    if upload_open:
        status_col, own_col = st.columns([4.2, 1.2])
    else:
        status_col = st.container()
        own_col = None
    status_slot = status_col.empty()
    if own_col is not None:
        with own_col:
            _render_own_pdf_toggle()
    return status_slot


def _render_own_pdf_toggle() -> None:
    st.markdown('<div class="app-own-pdf">', unsafe_allow_html=True)
    if st.button(
        CLIENT_COPY["own_pdf_link"],
        key="own_pdf_toggle",
        help=CLIENT_COPY["own_pdf_help"],
    ):
        st.session_state[SHOW_OWN_PDF] = not bool(st.session_state.get(SHOW_OWN_PDF))
        st.session_state[OWN_PDF_MODE] = True
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)


def take_pdf_upload(*, upload_open: bool):
    """The file picker, when uploads are open and the visitor asked for it.

    Story: the visitor can send one PDF, up to the size on the caption.
    Steps: show the picker, refuse a file over the cap, otherwise return it.
    Downstream: ``resolve_upload`` reads the widget or the session cache.
    """
    uploader_key = f"pdf_uploader_{st.session_state[UPLOADER_KEY_VERSION]}"
    uploaded_file = None
    # Step 1: the picker stays closed until uploads are open and the visitor asked.
    if upload_open and (st.session_state.get(SHOW_OWN_PDF) or st.session_state.get(OWN_PDF_MODE)):
        uploaded_file = st.file_uploader(
            "PDF",
            type=["pdf"],
            key=uploader_key,
            label_visibility="collapsed",
            help=CLIENT_COPY["own_pdf_help"],
        )
        st.caption(CLIENT_COPY["upload_limit_hint"].format(limit=upload_limit_label()))
        # Step 2: a file over the cap is refused before it is indexed.
        if uploaded_file is not None and upload_exceeds_cap(len(uploaded_file.getvalue())):
            st.session_state[UPLOAD_LIMIT_MESSAGE] = CLIENT_COPY["upload_too_large"].format(
                limit=upload_limit_label()
            )
            st.session_state[UPLOADER_KEY_VERSION] += 1
            st.session_state[UPLOADER_WIDGET_HAD_FILE] = False
            st.rerun()
    return uploaded_file


def show_upload_limit_message() -> None:
    """Show the too-large message once, then drop it from session."""
    upload_limit_message = st.session_state.pop(UPLOAD_LIMIT_MESSAGE, None)
    if upload_limit_message:
        st.error(upload_limit_message)


def reset_when_file_removed(uploaded_file) -> None:
    """The visitor cleared the picker: drop the document and close the uploader.

    Story: clearing the picker returns the page to the empty document line.
    Steps: notice a file that was there and is gone, then reset and rerun.
    Downstream: the sample can load again on the next paint.
    """
    prev_uploader_had_file = st.session_state.get(UPLOADER_WIDGET_HAD_FILE, False)
    curr_uploader_has_file = uploaded_file is not None
    # Step 1: a file that disappeared means the visitor cleared the picker.
    if prev_uploader_had_file and not curr_uploader_has_file:
        if document_is_indexed() or st.session_state.get(UPLOADED_PDF_BYTES):
            reset_document_state(bump_uploader_key=True)
            st.session_state[UPLOADER_WIDGET_HAD_FILE] = False
            st.session_state[OWN_PDF_MODE] = False
            st.session_state[SHOW_OWN_PDF] = False
            st.rerun()
    # Step 2: remember whether this paint still has a widget file.
    st.session_state[UPLOADER_WIDGET_HAD_FILE] = curr_uploader_has_file


def resolve_upload(uploaded_file) -> tuple[bytes, str] | None:
    """Return file bytes and name from the widget or the session cache."""
    if uploaded_file is not None:
        return uploaded_file.getvalue(), uploaded_file.name
    cached_name = st.session_state.get(UPLOADED_PDF_NAME)
    cached_bytes = st.session_state.get(UPLOADED_PDF_BYTES)
    if cached_name and cached_bytes:
        return cached_bytes, cached_name
    return None


def cache_upload(file_bytes: bytes, file_name: str) -> str:
    """Keep the upload in session so a rerun does not lose the file buffer."""
    file_hash = hashlib.sha256(file_bytes).hexdigest()
    st.session_state[UPLOADED_PDF_BYTES] = file_bytes
    st.session_state[UPLOADED_PDF_NAME] = file_name
    st.session_state[UPLOADED_PDF_HASH] = file_hash
    return file_hash


def set_processed_document(file_name: str, file_hash: str) -> None:
    """Store which file is indexed and start a fresh chat."""
    st.session_state[LAST_PROCESSED_NAME] = file_name
    st.session_state[LAST_PROCESSED_HASH] = file_hash
    st.session_state[CURRENT_FILE] = file_name
    _reset_chat_state()


def set_indexed_doc_stats(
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


def reset_document_state(*, bump_uploader_key: bool = False) -> None:
    """Clear the index, the cached upload, and the chat.

    Story: a new document, a removed file, or a bad upload starts from empty.
    Steps: drop the index, the cache, and the chat, then mark the line empty.
    Downstream: preload or a new upload can fill the session again.
    """
    # Step 1: the index and the last processed file.
    st.session_state[VECTOR_STORE] = None
    st.session_state[CHUNKS] = None
    st.session_state[CURRENT_FILE] = None
    st.session_state[LAST_PROCESSED_NAME] = None
    st.session_state[LAST_PROCESSED_HASH] = None
    st.session_state[BM25_STATE] = None
    st.session_state[INDEXED_DOC_STATS] = None
    st.session_state[LAST_GENERATION_ERROR] = None
    st.session_state[SAMPLE_PRELOAD_FAILED] = False
    # Step 2: the cached bytes, the chat, and the empty status line.
    clear_cached_upload()
    _reset_chat_state()
    set_doc_status("empty", CLIENT_COPY["doc_empty"])
    if bump_uploader_key:
        st.session_state[UPLOADER_KEY_VERSION] += 1


def mark_upload_unreadable() -> None:
    """Drop a bad upload and leave Ask off until a valid document is ready.

    Clears the leftover index so answers cannot keep coming from the sample
    while an upload error is on screen. Offers the same Use sample NDA retry
    as a failed first-paint preload.
    """
    message = CLIENT_COPY["pdf_unreadable"]
    reset_document_state(bump_uploader_key=True)
    st.session_state[OWN_PDF_MODE] = True
    st.session_state[SHOW_OWN_PDF] = True
    st.session_state[SAMPLE_PRELOAD_FAILED] = True
    st.session_state[UPLOADER_WIDGET_HAD_FILE] = False
    set_doc_status("error", message)


def clear_cached_upload() -> None:
    """Drop persisted upload bytes when the document is cleared."""
    for key in _UPLOAD_CACHE_KEYS:
        st.session_state.pop(key, None)


def _reset_chat_state() -> None:
    """Clear question history while keeping the indexed document."""
    st.session_state[LAST_RETRIEVAL_MODE] = None
    st.session_state[LAST_GENERATION_ERROR] = None
    st.session_state[MESSAGES] = []
