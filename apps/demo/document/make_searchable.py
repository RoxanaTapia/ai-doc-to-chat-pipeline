"""Document: extract, chunk, and index one PDF so Ask can search it.

A file that is already indexed is reused. A new file is read on the status
line. A PDF that cannot be read shows an error and does not crash the page.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from ai_doc.build_index import IndexedPdf, build_index
from document.status import document_is_indexed, paint_status, reading_message, ready_message
from document.take_upload import (
    cache_upload,
    mark_upload_unreadable,
    reset_document_state,
    set_indexed_doc_stats,
    set_processed_document,
)
from setup.session import (
    BM25_STATE,
    CHUNKS,
    CURRENT_FILE,
    ENABLE_OCR,
    INDEXED_DOC_STATS,
    LAST_PROCESSED_HASH,
    VECTOR_STORE,
)
from setup.settings import DemoSettings
from tour.copy.sentences import CLIENT_COPY

logger = logging.getLogger(__name__)

_STEP_COPY = {
    "ingest": "progress_extract",
    "chunk": "progress_chunk",
    "embed": "progress_embed",
    "index": "progress_index",
}


def index_document(
    resolved_upload: tuple[bytes, str],
    *,
    status_slot: DeltaGenerator,
    settings: DemoSettings,
) -> None:
    """Reuse the index for the same file; otherwise read and index it.

    Story: a rerun of the same PDF should not extract again.
    Steps: cache the bytes, reuse a matching hash, otherwise read and index.
    Downstream: the status line turns ready when the vector store is in session.
    """
    file_bytes, file_name = resolved_upload
    # Step 1: keep the bytes so a rerun still has the file.
    uploaded_hash = cache_upload(file_bytes, file_name)
    # Step 2: the same hash with a live index is reused.
    if uploaded_hash == st.session_state[LAST_PROCESSED_HASH] and document_is_indexed():
        _reuse_index(file_name, settings=settings)
        return
    # Step 3: a new file is extracted, chunked, and indexed.
    read_and_index(
        file_bytes,
        file_name=file_name,
        uploaded_hash=uploaded_hash,
        status_slot=status_slot,
        settings=settings,
    )


def _reuse_index(file_name: str, *, settings: DemoSettings) -> None:
    """Keep the live index and mark the stats as reused."""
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


def read_and_index(
    file_bytes: bytes,
    *,
    file_name: str,
    uploaded_hash: str,
    status_slot: DeltaGenerator,
    settings: DemoSettings,
) -> None:
    """Extract, chunk, and index one PDF, painting each step on the status line.

    Story: a new PDF becomes chunks and a FAISS index for this session.
    Steps: write a temp file, call the engine, then store the result or report
    that the file has no text.
    Downstream: a PDF that cannot be read shows an error and reruns with the
    bad file cleared, so the page never crashes on it.
    """
    # One try/finally owns the temp file across every step, so this stays one function.
    tmp_path = None
    try:
        # Step 1: the PDF on disk, for the engine.
        paint_status(
            status_slot,
            "reading",
            reading_message(file_name, CLIENT_COPY["progress_prepare"]),
        )
        tmp_path = _write_temp_pdf(file_bytes)
        # Step 2: ingest, chunk, and index in the engine.
        indexed = build_index(
            tmp_path,
            enable_ocr=st.session_state[ENABLE_OCR],
            chunk_size=settings.document.chunk_size,
            chunk_overlap=settings.document.chunk_overlap,
            split_on_legal_headers=settings.document.split_on_legal_headers,
            embedding_model=settings.document.embedding_model,
            on_step=lambda step: _paint_index_step(status_slot, file_name, step),
        )
        # Step 3: store the index, or a calm "no text" line.
        if not indexed.chunks:
            _mark_no_text(
                indexed,
                file_name=file_name,
                uploaded_hash=uploaded_hash,
                status_slot=status_slot,
                settings=settings,
            )
        else:
            _store_index(
                indexed,
                file_name=file_name,
                uploaded_hash=uploaded_hash,
                status_slot=status_slot,
                settings=settings,
            )
    except (OSError, ValueError, RuntimeError):
        logger.exception("Could not read uploaded PDF %s", file_name)
        mark_upload_unreadable()
        paint_status(status_slot, "error", CLIENT_COPY["pdf_unreadable"])
        # Clear the bad widget file and show Use sample NDA on the next paint.
        st.rerun()
    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _write_temp_pdf(file_bytes: bytes) -> Path:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(file_bytes)
        return Path(tmp_file.name)


def _paint_index_step(status_slot: DeltaGenerator, file_name: str, step: str) -> None:
    """Paint the status line for one engine indexing step."""
    copy_key = _STEP_COPY.get(step)
    if copy_key is None:
        return
    paint_status(
        status_slot,
        "reading",
        reading_message(file_name, CLIENT_COPY[copy_key]),
    )


def _mark_no_text(
    indexed: IndexedPdf,
    *,
    file_name: str,
    uploaded_hash: str,
    status_slot: DeltaGenerator,
    settings: DemoSettings,
) -> None:
    reset_document_state()
    st.session_state[CHUNKS] = []
    set_processed_document(file_name, uploaded_hash)
    set_indexed_doc_stats(
        file_name=file_name,
        pages=len(indexed.page_docs),
        chars=indexed.char_count,
        reused_index=False,
        header_split=settings.document.split_on_legal_headers,
        text_pages=indexed.text_pages,
        blank_pages=indexed.blank_pages,
    )
    paint_status(
        status_slot,
        "error",
        CLIENT_COPY["no_extractable_text"],
    )


def _store_index(
    indexed: IndexedPdf,
    *,
    file_name: str,
    uploaded_hash: str,
    status_slot: DeltaGenerator,
    settings: DemoSettings,
) -> None:
    """Keep the engine index in session and mark the document ready."""
    st.session_state[CHUNKS] = indexed.chunks
    st.session_state[BM25_STATE] = None
    st.session_state[VECTOR_STORE] = indexed.vector_store
    set_processed_document(file_name, uploaded_hash)
    set_indexed_doc_stats(
        file_name=file_name,
        pages=len(indexed.page_docs),
        chars=indexed.char_count,
        reused_index=False,
        header_split=settings.document.split_on_legal_headers,
        chunks=len(indexed.chunks),
        text_pages=indexed.text_pages,
        blank_pages=indexed.blank_pages,
    )
    paint_status(status_slot, "ready", ready_message(file_name))
