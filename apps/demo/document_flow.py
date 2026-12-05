"""The document phase: sample or upload, then extract, chunk, and index.

The status line, the uploader, and the own-PDF toggle live in the header row
painted here. The ask phase needs the status slot and the upload it saw.
"""

from __future__ import annotations

import logging
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import streamlit as st
from langchain_core.documents import Document
from streamlit.delta_generator import DeltaGenerator

from ai_doc.rag import resolve_llm_provider_name
from ai_doc.rag.chunk import chunk_pages
from ai_doc.rag.index import build_faiss_index, sample_index_for
from ai_doc.rag.ingest import extract_pdf, page_text_counts
from page_copy import (
    _CLIENT_COPY,
    _render_client_hero,
    _render_privacy_badge,
    request_is_operator,
)
from session_upload import (
    SAMPLE_NDA_NAME,
    _cache_upload,
    _document_is_indexed,
    _reading_message,
    _ready_message,
    _render_document_status,
    _reset_document_state,
    _resolve_upload,
    _set_dev_index_logs,
    _set_indexed_doc_stats,
    _set_processed_document,
    enforce_sample_only,
    mark_sample_preload_failed,
    mark_upload_unreadable,
    paint_status,
    preload_sample_nda,
    render_sample_preload_error,
)
from setup.session_keys import (
    BM25_STATE,
    CHUNKS,
    CURRENT_FILE,
    DEVELOPER_MODE,
    DUMMY_GENERATOR_ONLY,
    ENABLE_OCR,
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
from usage_caps import upload_controls_open, upload_exceeds_cap, upload_limit_label

logger = logging.getLogger(__name__)

RAW_PREVIEW_CHARS = 2000
CHUNK_PREVIEW_COUNT = 3
CHUNK_PREVIEW_CHARS = 300


@dataclass(frozen=True)
class DocumentView:
    """What the ask phase needs from the document phase."""

    status_slot: DeltaGenerator
    uploaded_file: Any
    resolved_upload: tuple[bytes, str] | None
    chat_ready: bool


@dataclass(frozen=True)
class Extraction:
    """Pages read from one PDF, plus the counts the stats line shows."""

    page_docs: list[Document]
    char_count: int
    text_pages: int
    blank_pages: int


def render_document(*, settings: DemoSettings, show_sidebar: bool) -> DocumentView:
    """Load the sample or the visitor's PDF and make it searchable.

    Story: visitors get the sample NDA on first paint; operators may upload.
    Steps: gate uploads, preload the sample, paint the hero and header row,
    take an upload, then index whatever document this session holds.
    Downstream: ``chat_ready`` turns on the ask box; ``status_slot`` is the
    line the ask phase paints "answering" into.
    """
    # Step 1: only operators (or an open demo) get the uploader.
    operator = request_is_operator()
    upload_open = upload_controls_open(operator=operator)
    enforce_sample_only(upload_open=upload_open)
    # Step 2: the walkthrough NDA, from the warm index.
    if preload_sample_nda():
        _load_sample_index(settings=settings)
    # Step 3: hero, then the privacy / status / own-PDF row.
    _render_client_hero(hide_sidebar=not show_sidebar)
    status_slot = _render_toolbar(upload_open=upload_open)
    # Step 4: the uploader, its size cap, and a removed file.
    uploaded_file = _render_uploader(upload_open=upload_open)
    _show_upload_limit_message()
    _reset_when_file_removed(uploaded_file)
    # Step 5: status line, then index the document when it is new.
    resolved_upload = _resolve_upload(uploaded_file)
    _render_document_status(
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
        chat_ready=_document_is_indexed(),
    )


def _load_sample_index(*, settings: DemoSettings) -> None:
    try:
        cached = sample_index_for(
            settings.embedding_model,
            settings.chunk_size,
            settings.chunk_overlap,
            settings.split_on_legal_headers,
        )
        _cache_upload(cached["bytes"], SAMPLE_NDA_NAME)
        st.session_state[CHUNKS] = cached["chunks"]
        st.session_state[VECTOR_STORE] = cached["vector_store"]
        st.session_state[BM25_STATE] = None
        _set_processed_document(SAMPLE_NDA_NAME, cached["hash"])
        _set_indexed_doc_stats(
            file_name=SAMPLE_NDA_NAME,
            pages=cached["pages"],
            chars=cached["chars"],
            reused_index=True,
            header_split=settings.split_on_legal_headers,
            chunks=len(cached["chunks"]),
            text_pages=cached.get("text_pages"),
            blank_pages=cached.get("blank_pages"),
        )
    except (OSError, ValueError, RuntimeError, ImportError):
        mark_sample_preload_failed()


def _render_toolbar(*, upload_open: bool) -> DeltaGenerator:
    """Privacy badge, the one status line, and the own-PDF toggle on one row."""
    st.markdown('<div class="app-toolbar-mark" aria-hidden="true"></div>', unsafe_allow_html=True)
    if upload_open:
        privacy_col, status_col, own_col = st.columns([1.1, 2.2, 1.4])
    else:
        privacy_col, status_col = st.columns([1.1, 2.2])
        own_col = None
    with privacy_col:
        _render_privacy_badge(
            resolve_llm_provider_name(dummy_mode=st.session_state[DUMMY_GENERATOR_ONLY])
        )
    status_slot = status_col.empty()
    if own_col is not None:
        with own_col:
            _render_own_pdf_toggle()
    return status_slot


def _render_own_pdf_toggle() -> None:
    st.markdown('<div class="app-own-pdf">', unsafe_allow_html=True)
    if st.button(
        _CLIENT_COPY["own_pdf_link"],
        key="own_pdf_toggle",
        help=_CLIENT_COPY["own_pdf_help"],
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
            help=_CLIENT_COPY["own_pdf_help"],
        )
        st.caption(_CLIENT_COPY["upload_limit_hint"].format(limit=upload_limit_label()))
        if uploaded_file is not None and upload_exceeds_cap(len(uploaded_file.getvalue())):
            st.session_state[UPLOAD_LIMIT_MESSAGE] = _CLIENT_COPY["upload_too_large"].format(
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
        if _document_is_indexed() or st.session_state.get(UPLOADED_PDF_BYTES):
            _reset_document_state(bump_uploader_key=True)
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
    uploaded_hash = _cache_upload(file_bytes, file_name)
    if uploaded_hash == st.session_state[LAST_PROCESSED_HASH] and _document_is_indexed():
        _reuse_index(file_name, settings=settings)
        return
    _read_and_index(
        file_bytes,
        file_name=file_name,
        uploaded_hash=uploaded_hash,
        status_slot=status_slot,
        settings=settings,
    )


def _reuse_index(file_name: str, *, settings: DemoSettings) -> None:
    st.session_state[CURRENT_FILE] = file_name
    prev = st.session_state[INDEXED_DOC_STATS] or {}
    _set_indexed_doc_stats(
        file_name=file_name,
        pages=int(prev.get("pages", 0)),
        chars=int(prev.get("chars", 0)),
        reused_index=True,
        header_split=settings.split_on_legal_headers,
        chunks=prev.get("chunks"),
        text_pages=prev.get("text_pages"),
        blank_pages=prev.get("blank_pages"),
    )


def _read_and_index(
    file_bytes: bytes,
    *,
    file_name: str,
    uploaded_hash: str,
    status_slot: DeltaGenerator,
    settings: DemoSettings,
) -> None:
    """Extract, chunk, and index one PDF, painting each step on the status line.

    Story: a new PDF becomes chunks and a FAISS index for this session.
    Steps: write a temp file, extract pages, chunk them, then index or report
    that the file has no text.
    Downstream: a PDF that cannot be read shows an error and reruns with the
    bad file cleared, so the page never crashes on it.
    """
    tmp_path = None
    try:
        # Step 1: the PDF on disk, for the extractor.
        paint_status(
            status_slot,
            "reading",
            _reading_message(file_name, _CLIENT_COPY["progress_prepare"]),
        )
        tmp_path = _write_temp_pdf(file_bytes)
        # Step 2: pages and text.
        extraction = _extract(tmp_path, file_name=file_name, status_slot=status_slot)
        # Step 3: chunks.
        chunks = _chunk(extraction, file_name=file_name, status_slot=status_slot, settings=settings)
        # Step 4: an index, or a calm "no text" line.
        if not chunks:
            _mark_no_text(
                extraction,
                file_name=file_name,
                uploaded_hash=uploaded_hash,
                status_slot=status_slot,
                settings=settings,
            )
        else:
            _build_index(
                chunks,
                extraction=extraction,
                file_name=file_name,
                uploaded_hash=uploaded_hash,
                status_slot=status_slot,
                settings=settings,
            )
    except (OSError, ValueError, RuntimeError):
        logger.exception("Could not read uploaded PDF %s", file_name)
        mark_upload_unreadable()
        paint_status(status_slot, "error", _CLIENT_COPY["pdf_unreadable"])
        # Clear the bad widget file and show Use sample NDA on the next paint.
        st.rerun()
    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _write_temp_pdf(file_bytes: bytes) -> Path:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(file_bytes)
        return Path(tmp_file.name)


def _extract(tmp_path: Path, *, file_name: str, status_slot: DeltaGenerator) -> Extraction:
    """Read pages (OCR when on) and show the developer extraction notes."""
    paint_status(
        status_slot,
        "reading",
        _reading_message(file_name, _CLIENT_COPY["progress_extract"]),
    )
    extracted = extract_pdf(tmp_path, enable_ocr=st.session_state[ENABLE_OCR])
    page_docs = extracted.page_docs
    extracted_text = extracted.preview_text
    paint_status(
        status_slot,
        "reading",
        _reading_message(file_name, _CLIENT_COPY["progress_chunk"]),
    )
    extracted_char_count = len(extracted_text.strip())
    text_pages, blank_pages = page_text_counts(page_docs)
    developer_mode = st.session_state[DEVELOPER_MODE]
    if developer_mode:
        st.caption(
            f"Extraction: **{len(page_docs)}** pages · **{extracted_char_count:,}** characters"
        )
    _render_ocr_status(
        enable_ocr=st.session_state[ENABLE_OCR],
        scanned_pages_detected=extracted.scanned_pages_detected,
        ocr_pages_attempted=extracted.ocr_pages_attempted,
        ocr_pages_used=extracted.ocr_pages_used,
        ocr_warning=extracted.ocr_warning,
        developer_mode=developer_mode,
    )
    if developer_mode and extracted_char_count > 0:
        with st.expander("Raw extraction preview (first 2000 chars)", expanded=False):
            st.text_area("Extracted text sample", extracted_text[:RAW_PREVIEW_CHARS], height=260)
    return Extraction(
        page_docs=page_docs,
        char_count=extracted_char_count,
        text_pages=text_pages,
        blank_pages=blank_pages,
    )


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


def _chunk(
    extraction: Extraction,
    *,
    file_name: str,
    status_slot: DeltaGenerator,
    settings: DemoSettings,
) -> list[Document]:
    """Split pages into chunks, then say the next step is embedding."""
    chunks = chunk_pages(
        extraction.page_docs,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        split_on_legal_headers=settings.split_on_legal_headers,
    )
    paint_status(
        status_slot,
        "reading",
        _reading_message(file_name, _CLIENT_COPY["progress_embed"]),
    )
    _log_chunking(chunks, settings=settings)
    return chunks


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


def _mark_no_text(
    extraction: Extraction,
    *,
    file_name: str,
    uploaded_hash: str,
    status_slot: DeltaGenerator,
    settings: DemoSettings,
) -> None:
    _reset_document_state()
    st.session_state[CHUNKS] = []
    _set_processed_document(file_name, uploaded_hash)
    _set_indexed_doc_stats(
        file_name=file_name,
        pages=len(extraction.page_docs),
        chars=extraction.char_count,
        reused_index=False,
        header_split=settings.split_on_legal_headers,
        text_pages=extraction.text_pages,
        blank_pages=extraction.blank_pages,
    )
    paint_status(
        status_slot,
        "error",
        "No extractable text in this PDF. Try a file with selectable text.",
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


def _build_index(
    chunks: list[Document],
    *,
    extraction: Extraction,
    file_name: str,
    uploaded_hash: str,
    status_slot: DeltaGenerator,
    settings: DemoSettings,
) -> None:
    """Embed the chunks into FAISS and mark the document ready."""
    if st.session_state[DEVELOPER_MODE]:
        _show_first_chunks(chunks)
    st.session_state[CHUNKS] = chunks
    st.session_state[BM25_STATE] = None
    had_existing_index = st.session_state[VECTOR_STORE] is not None
    paint_status(
        status_slot,
        "reading",
        _reading_message(file_name, _CLIENT_COPY["progress_index"]),
    )
    start = time.time()
    vector_store = build_faiss_index(st.session_state[CHUNKS], settings.embedding_model)
    st.session_state[VECTOR_STORE] = vector_store
    took = time.time() - start
    if st.session_state[DEVELOPER_MODE]:
        _set_dev_index_logs(
            faiss_msg=(
                f"FAISS index {'re-' if had_existing_index else ''}created "
                f"with {vector_store.index.ntotal} vectors • took {took:.1f} s"
            ),
        )
    _set_processed_document(file_name, uploaded_hash)
    _set_indexed_doc_stats(
        file_name=file_name,
        pages=len(extraction.page_docs),
        chars=extraction.char_count,
        reused_index=False,
        header_split=settings.split_on_legal_headers,
        chunks=len(chunks),
        text_pages=extraction.text_pages,
        blank_pages=extraction.blank_pages,
    )
    paint_status(status_slot, "ready", _ready_message(file_name))
