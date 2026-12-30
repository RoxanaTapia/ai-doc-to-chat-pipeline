"""Document: load the walkthrough NDA on first paint.

The sample bytes and the warm index land in session so Ask can start
without a widget upload. A failed preload shows a short retry.
"""

from __future__ import annotations

import streamlit as st

from ai_doc.rag.index.sample import SAMPLE_NDA_NAME, sample_index_for, sample_nda_path
from document.status import document_is_indexed, set_doc_status
from document.take_upload import (
    cache_upload,
    clear_cached_upload,
    reset_document_state,
    set_indexed_doc_stats,
    set_processed_document,
)
from setup.session import (
    BM25_STATE,
    CHUNKS,
    CURRENT_FILE,
    DOC_STATUS_DETAIL,
    OWN_PDF_MODE,
    SAMPLE_PRELOAD_FAILED,
    SHOW_OWN_PDF,
    UPLOADED_PDF_BYTES,
    UPLOADED_PDF_NAME,
    VECTOR_STORE,
)
from setup.settings import DemoSettings
from tour.copy.pick_sentence import sample_preload_error_copy, should_preload_sample
from tour.copy.sentences import CLIENT_COPY


def enforce_sample_only(*, upload_open: bool) -> None:
    """Drop a visitor PDF when uploads are off, so the sample NDA can load.

    Story: a closed demo stays on the sample.
    Steps: leave an open demo alone, otherwise drop a visitor file.
    Downstream: preload can put the sample NDA back.
    """
    # Step 1: an open demo keeps the visitor file.
    if upload_open:
        return
    # Step 2: close the picker and drop a file that is not the sample.
    st.session_state[OWN_PDF_MODE] = False
    st.session_state[SHOW_OWN_PDF] = False
    name = st.session_state.get(UPLOADED_PDF_NAME) or st.session_state.get(CURRENT_FILE)
    if name and name != SAMPLE_NDA_NAME:
        reset_document_state(bump_uploader_key=True)


def preload_sample_nda() -> bool:
    """Load the walkthrough NDA on first paint when the visitor has not uploaded.

    Story: first paint should already have the sample, unless the visitor chose a PDF.
    Steps: skip a failed preload, skip own-PDF mode, then load the sample.
    Downstream: ``load_sample_index`` fills the warm index when this returns True.
    """
    # Step 1: a failed preload waits for the retry button.
    if st.session_state.get(SAMPLE_PRELOAD_FAILED):
        return False
    own_pdf_mode = bool(st.session_state.get(OWN_PDF_MODE))
    has_upload = bool(st.session_state.get(UPLOADED_PDF_BYTES)) or bool(
        st.session_state.get(CURRENT_FILE)
    )
    # Step 2: only first paint, with no visitor file, loads the sample.
    if not should_preload_sample(
        own_pdf_mode=own_pdf_mode,
        has_upload=has_upload,
        is_indexed=document_is_indexed(),
    ):
        return False
    return load_sample_nda()


def load_sample_nda() -> bool:
    """Cache the walkthrough NDA so indexing starts without a widget upload.

    Story: the sample is already on disk. The page only needs its bytes.
    Steps: find the file, reset the last document, cache the bytes, mark reading.
    Downstream: the warm index fills chunks and the vector store.
    """
    # Step 1: the sample file must be on disk.
    path = sample_nda_path()
    if not path.is_file():
        set_doc_status("error", CLIENT_COPY["sample_missing"])
        return False
    # Step 2: drop the last document and keep the sample bytes.
    reset_document_state(bump_uploader_key=True)
    st.session_state[OWN_PDF_MODE] = False
    cache_upload(path.read_bytes(), SAMPLE_NDA_NAME)
    set_doc_status(
        "reading",
        CLIENT_COPY["doc_reading"].format(
            name=SAMPLE_NDA_NAME,
            step=CLIENT_COPY["progress_prepare"],
        ),
    )
    return True


def load_sample_index(*, settings: DemoSettings) -> None:
    """Fill the session from the warm sample index.

    Story: the sample NDA is indexed once per process, then reused.
    Steps: read the warm index, cache the bytes, store chunks and stats.
    Downstream: Ask can run as soon as the vector store is in session.
    """
    try:
        # Step 1: the warm index for this chunking and embedding setup.
        cached = sample_index_for(
            settings.document.embedding_model,
            settings.document.chunk_size,
            settings.document.chunk_overlap,
            settings.document.split_on_legal_headers,
        )
        # Step 2: bytes, chunks, and the ready stats.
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


def render_sample_preload_error() -> None:
    """Short error plus a Use sample NDA retry when first-paint indexing fails.

    Story: a failed sample load stays calm and offers one retry.
    Steps: show the error, then reload the sample when the visitor asks.
    Downstream: a successful retry reruns so the warm index can fill.
    """
    # Step 1: nothing to show when preload succeeded.
    if not st.session_state.get(SAMPLE_PRELOAD_FAILED):
        return
    copy = sample_preload_error_copy()
    detail = st.session_state.get(DOC_STATUS_DETAIL) or copy["error"]
    st.error(detail)
    # Step 2: Use sample NDA tries the walkthrough file again.
    if st.button(copy["retry"], key="retry_sample_nda"):
        if retry_sample_nda():
            st.rerun()


def retry_sample_nda() -> bool:
    """Clear the preload error and try the walkthrough NDA again."""
    st.session_state[SAMPLE_PRELOAD_FAILED] = False
    return load_sample_nda()


def mark_sample_preload_failed() -> None:
    """Stop the first-paint spinner and remember a short retry banner.

    Story: a failed sample load must not leave a spinner on screen.
    Steps: drop the cached bytes, remember the failure, paint the error line.
    Downstream: the retry button offers Use sample NDA.
    """
    copy = sample_preload_error_copy()
    clear_cached_upload()
    st.session_state[SAMPLE_PRELOAD_FAILED] = True
    set_doc_status("error", copy["error"])
