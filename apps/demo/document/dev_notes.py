"""Phase B, document: developer-only notes from extract, chunk, and index."""

from __future__ import annotations

import streamlit as st
from langchain_core.documents import Document

from document.upload import _set_dev_index_logs
from setup.session_keys import DEVELOPER_MODE
from setup.settings import DemoSettings

CHUNK_PREVIEW_COUNT = 3
CHUNK_PREVIEW_CHARS = 300


def _render_ocr_status(
    *,
    enable_ocr: bool,
    scanned_pages_detected: int,
    ocr_pages_attempted: int,
    ocr_pages_used: int,
    ocr_warning: str | None,
    developer_mode: bool,
) -> None:
    """Render OCR diagnostics and user-facing warnings after extraction."""
    if not enable_ocr:
        return

    if scanned_pages_detected > 0 and developer_mode:
        ocr_missed_pages = max(0, ocr_pages_attempted - ocr_pages_used)
        st.caption(
            "OCR diagnostics: "
            f"scanned pages detected={scanned_pages_detected}, "
            f"OCR applied={ocr_pages_used}, "
            f"OCR unresolved={ocr_missed_pages}"
        )

    if not developer_mode:
        return

    if ocr_pages_used > 0:
        st.caption(f"OCR used on {ocr_pages_used} page(s). Results may vary by scan quality.")
    elif scanned_pages_detected > 0 and ocr_warning:
        st.caption(ocr_warning)


def _log_chunking(chunks: list[Document], *, settings: DemoSettings) -> None:
    if not st.session_state[DEVELOPER_MODE]:
        return
    split_note = " · header split ON" if settings.split_on_legal_headers else ""
    _set_dev_index_logs(
        chunks_msg=(
            f"Created {len(chunks)} chunks "
            f"(size={settings.chunk_size}, overlap={settings.chunk_overlap}{split_note})"
        ),
    )


def _show_first_chunks(chunks: list[Document]) -> None:
    with st.expander("First 3 chunks (debug view)", expanded=False):
        for i, chunk in enumerate(chunks[:CHUNK_PREVIEW_COUNT], 1):
            preview = (
                chunk.page_content[:CHUNK_PREVIEW_CHARS] + "..."
                if len(chunk.page_content) > CHUNK_PREVIEW_CHARS
                else chunk.page_content
            )
            st.markdown(
                f"**Chunk {i}** ({len(chunk.page_content)} chars, "
                f"page ~{chunk.metadata.get('page', 'N/A')}, "
                f"start index: {chunk.metadata.get('start_index', 'N/A')})"
            )
            st.text(preview)


def _log_faiss(vector_store, *, rebuilt: bool, took: float) -> None:
    if not st.session_state[DEVELOPER_MODE]:
        return
    _set_dev_index_logs(
        faiss_msg=(
            f"FAISS index {'re-' if rebuilt else ''}created "
            f"with {vector_store.index.ntotal} vectors • took {took:.1f} s"
        ),
    )
