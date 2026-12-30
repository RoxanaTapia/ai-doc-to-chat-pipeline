"""Phase B, document: load the sample or the visitor's PDF and make it searchable.

The status line, the uploader, and the own-PDF toggle live in the header row
painted here. The question phase needs the status slot and the upload it saw.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from ai_doc.rag.index.sample import SAMPLE_NDA_NAME, sample_index_for
from document.index_steps import read_and_index
from document.status import document_is_indexed, render_document_status
from document.upload import (
    cache_upload,
    enforce_sample_only,
    mark_sample_preload_failed,
    preload_sample_nda,
    render_sample_preload_error,
    reset_document_state,
    resolve_upload,
    set_indexed_doc_stats,
    set_processed_document,
)
from setup.session_keys import (
    BM25_STATE,
    CHUNKS,
    CURRENT_FILE,
    INDEXED_DOC_STATS,
    LAST_PROCESSED_HASH,
    OWN_PDF_MODE,
    SHOW_OWN_PDF,
    UPLOAD_LIMIT_MESSAGE,
    UPLOADED_PDF_BYTES,
    UPLOADER_KEY_VERSION,
    UPLOADER_WIDGET_HAD_FILE,
    VECTOR_STORE,
)
from setup.settings import DemoSettings
from setup.uploads import upload_controls_open, upload_exceeds_cap, upload_limit_label
from shared.page_chrome import request_is_operator
from shared.page_copy import CLIENT_COPY


@dataclass(frozen=True)
class DocumentView:
    """What the question phase needs from the document phase."""

    status_slot: DeltaGenerator
    uploaded_file: Any
    resolved_upload: tuple[bytes, str] | None
    chat_ready: bool


def prepare_document(*, settings: DemoSettings) -> None:
    """Load the sample index before either pane paints.

    Story: the viewer needs the PDF bytes, and the chat needs the index.
    Steps: gate uploads, then preload the sample.
    Downstream: ``render_document`` paints the status in the chat column.
    """
    # Step 1: only operators (or an open demo) get the uploader.
    operator = request_is_operator()
    upload_open = upload_controls_open(operator=operator)
    enforce_sample_only(upload_open=upload_open)
    # Step 2: the sample NDA, from the warm index.
    if preload_sample_nda():
        _load_sample_index(settings=settings)


def render_document(*, settings: DemoSettings, show_sidebar: bool) -> DocumentView:
    """Load the sample or the visitor's PDF and make it searchable.

    Story: visitors get the sample NDA on first paint; operators may upload.
    Steps: gate uploads, preload the sample, paint the header row,
    take an upload, then index
    whatever document this session holds.
    Downstream: ``chat_ready`` turns on the ask box; ``status_slot`` is the
    line the ask phase paints "answering" into.
    """
    # Step 1: preload already ran. This column only paints status and the uploader.
    operator = request_is_operator()
    upload_open = upload_controls_open(operator=operator)
    # Step 2: the status line. The story and the viewer are painted around this phase.
    status_slot = _render_toolbar(upload_open=upload_open)
    # Step 4: the uploader, its size cap, and a removed file.
    uploaded_file = _render_uploader(upload_open=upload_open)
    _show_upload_limit_message()
    _reset_when_file_removed(uploaded_file)
    # Step 5: status line, then index. The page sheet paints later, from the cite phase.
    resolved_upload = resolve_upload(uploaded_file)
    render_document_status(
        uploaded_file=uploaded_file,
        resolved_upload=resolved_upload,
        slot=status_slot,
    )
    render_sample_preload_error()
    if resolved_upload is not None:
        _index_document(resolved_upload, status_slot=status_slot, settings=settings)
    return DocumentView(
        status_slot=status_slot,
        uploaded_file=uploaded_file,
        resolved_upload=resolved_upload,
        chat_ready=document_is_indexed(),
    )


def _load_sample_index(*, settings: DemoSettings) -> None:
    try:
        cached = sample_index_for(
            settings.document.embedding_model,
            settings.document.chunk_size,
            settings.document.chunk_overlap,
            settings.document.split_on_legal_headers,
        )
        cache_upload(cached["bytes"], SAMPLE_NDA_NAME)
        st.session_state[CHUNKS] = cached["chunks"]
        st.session_state[VECTOR_STORE] = cached["vector_store"]
        st.session_state[BM25_STATE] = None
        set_processed_document(SAMPLE_NDA_NAME, cached["hash"])
        set_indexed_doc_stats(
            file_name=SAMPLE_NDA_NAME,
            pages=cached["pages"],
            chars=cached["chars"],
            reused_index=True,
            header_split=settings.document.split_on_legal_headers,
            chunks=len(cached["chunks"]),
            text_pages=cached.get("text_pages"),
            blank_pages=cached.get("blank_pages"),
        )
    except (OSError, ValueError, RuntimeError, ImportError):
        mark_sample_preload_failed()


def _render_toolbar(*, upload_open: bool) -> DeltaGenerator:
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


def _render_uploader(*, upload_open: bool):
    """The file picker, when uploads are open and the visitor asked for it."""
    uploader_key = f"pdf_uploader_{st.session_state[UPLOADER_KEY_VERSION]}"
    uploaded_file = None
    if upload_open and (st.session_state.get(SHOW_OWN_PDF) or st.session_state.get(OWN_PDF_MODE)):
        uploaded_file = st.file_uploader(
            "PDF",
            type=["pdf"],
            key=uploader_key,
            label_visibility="collapsed",
            help=CLIENT_COPY["own_pdf_help"],
        )
        st.caption(CLIENT_COPY["upload_limit_hint"].format(limit=upload_limit_label()))
        if uploaded_file is not None and upload_exceeds_cap(len(uploaded_file.getvalue())):
            st.session_state[UPLOAD_LIMIT_MESSAGE] = CLIENT_COPY["upload_too_large"].format(
                limit=upload_limit_label()
            )
            st.session_state[UPLOADER_KEY_VERSION] += 1
            st.session_state[UPLOADER_WIDGET_HAD_FILE] = False
            st.rerun()
    return uploaded_file


def _show_upload_limit_message() -> None:
    upload_limit_message = st.session_state.pop(UPLOAD_LIMIT_MESSAGE, None)
    if upload_limit_message:
        st.error(upload_limit_message)


def _reset_when_file_removed(uploaded_file) -> None:
    """The visitor cleared the picker: drop the document and close the uploader."""
    prev_uploader_had_file = st.session_state.get(UPLOADER_WIDGET_HAD_FILE, False)
    curr_uploader_has_file = uploaded_file is not None
    if prev_uploader_had_file and not curr_uploader_has_file:
        if document_is_indexed() or st.session_state.get(UPLOADED_PDF_BYTES):
            reset_document_state(bump_uploader_key=True)
            st.session_state[UPLOADER_WIDGET_HAD_FILE] = False
            st.session_state[OWN_PDF_MODE] = False
            st.session_state[SHOW_OWN_PDF] = False
            st.rerun()
    st.session_state[UPLOADER_WIDGET_HAD_FILE] = curr_uploader_has_file


def _index_document(
    resolved_upload: tuple[bytes, str],
    *,
    status_slot: DeltaGenerator,
    settings: DemoSettings,
) -> None:
    """Reuse the index for the same file; otherwise read and index it."""
    file_bytes, file_name = resolved_upload
    uploaded_hash = cache_upload(file_bytes, file_name)
    if uploaded_hash == st.session_state[LAST_PROCESSED_HASH] and document_is_indexed():
        _reuse_index(file_name, settings=settings)
        return
    read_and_index(
        file_bytes,
        file_name=file_name,
        uploaded_hash=uploaded_hash,
        status_slot=status_slot,
        settings=settings,
    )


def _reuse_index(file_name: str, *, settings: DemoSettings) -> None:
    st.session_state[CURRENT_FILE] = file_name
    prev = st.session_state[INDEXED_DOC_STATS] or {}
    set_indexed_doc_stats(
        file_name=file_name,
        pages=int(prev.get("pages", 0)),
        chars=int(prev.get("chars", 0)),
        reused_index=True,
        header_split=settings.document.split_on_legal_headers,
        chunks=prev.get("chunks"),
        text_pages=prev.get("text_pages"),
        blank_pages=prev.get("blank_pages"),
    )
