"""Phase B, document: developer-only notes from extract, chunk, and index."""

from __future__ import annotations

import streamlit as st

from ai_doc.rag.chunking.chunk import Chunk
from document.upload import set_dev_index_logs
from setup.session_keys import DEVELOPER_MODE
from setup.settings import DemoSettings

CHUNK_PREVIEW_COUNT = 3
CHUNK_PREVIEW_CHARS = 300


def render_ocr_status(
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


def log_chunking(chunks: list[Chunk], *, settings: DemoSettings) -> None:
    """Remember how many chunks the new PDF became.

    Story: developers can see the chunk count after a file is split.
    Steps: skip the note unless developer mode is on, then store one line.
    Downstream: the ready line shows this note under the document status.
    """
    if not st.session_state[DEVELOPER_MODE]:
        return
    split_note = " · header split ON" if settings.document.split_on_legal_headers else ""
    set_dev_index_logs(
        chunks_msg=(
            f"Created {len(chunks)} chunks "
            f"(size={settings.document.chunk_size}, "
            f"overlap={settings.document.chunk_overlap}{split_note})"
        ),
    )


def show_first_chunks(chunks: list[Chunk]) -> None:
    """Show the first few chunks so a developer can check the split.

    Story: the start of the index is visible before embedding finishes.
    Steps: open a collapsed panel and print each preview.
    Downstream: only the developer indexing path calls this.
    """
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


def log_faiss(vector_store, *, rebuilt: bool, took: float) -> None:
    """Remember how long the FAISS index took.

    Story: developers can see whether the index was rebuilt and how large it is.
    Steps: skip the note unless developer mode is on, then store one line.
    Downstream: the ready line shows this note under the document status.
    """
    if not st.session_state[DEVELOPER_MODE]:
        return
    set_dev_index_logs(
        faiss_msg=(
            f"FAISS index {'re-' if rebuilt else ''}created "
            f"with {vector_store.index.ntotal} vectors • took {took:.1f} s"
        ),
    )
