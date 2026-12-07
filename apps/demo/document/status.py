"""Phase B, document: the one status line that tells the visitor when they can ask."""

from __future__ import annotations

import html

import streamlit as st

from ai_doc.rag.index.sample import SAMPLE_NDA_NAME
from document.preview import painted_page
from setup.session_keys import (
    CURRENT_FILE,
    DEV_INDEX_LOGS,
    DEVELOPER_MODE,
    DOC_STATUS,
    DOC_STATUS_DETAIL,
    INDEXED_DOC_STATS,
    LAST_GENERATION_ERROR,
    OPEN_PAGE_PREVIEW,
    UPLOADED_PDF_BYTES,
    UPLOADED_PDF_NAME,
    VECTOR_STORE,
)
from shared.page_copy import (
    CLIENT_COPY,
    SAMPLE_DOCUMENT_TITLE,
    human_document_name,
    sample_document_line,
)

_STATUS_KINDS = frozenset({"empty", "reading", "ready", "answering", "error"})
# The sample document chip opens this page. Source chips use other ids.
SAMPLE_PAGE_PREVIEW = "sample-doc:1"


def paint_status(slot, kind: str, message: str) -> None:
    """Draw the one status pill and remember it.

    The sample document uses a card with its human title, never the filename.
    """
    set_doc_status(kind, message)
    safe = html.escape(message)
    card = kind == "ready" and SAMPLE_DOCUMENT_TITLE in (message or "")
    classes = f"app-status app-status--{kind}"
    if card:
        classes += " app-doc-card app-doc-card--control"
    # One container so the status node and the chip button both stay on the row.
    # The empty slot would keep only the last call.
    holder = slot.container()
    holder.markdown(
        f'<div class="{classes}" role="status">{safe}</div>',
        unsafe_allow_html=True,
    )
    # Step 2: the sample chip is a button. The status div stays for the busy line.
    if card:
        holder.button(
            message,
            key="sample_doc_chip",
            help="Open page 1.",
            on_click=_toggle_sample_page,
        )


def render_document_status(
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
    if kind == "ready" and st.session_state[DEVELOPER_MODE]:
        _render_dev_index_notes()
    return target


def _derive_document_status(
    *,
    uploaded_file,
    resolved_upload: tuple[bytes, str] | None,
) -> tuple[str, str]:
    """Pick empty / reading / ready / answering / error from session + upload."""
    if st.session_state.get(DOC_STATUS) == "answering":
        return "answering", CLIENT_COPY["doc_answering"]

    err = st.session_state.get(LAST_GENERATION_ERROR) or {}
    if err.get("user_reason"):
        return "error", str(err["user_reason"])
    if st.session_state.get(DOC_STATUS) == "error" and st.session_state.get(DOC_STATUS_DETAIL):
        return "error", st.session_state[DOC_STATUS_DETAIL]

    stats = st.session_state.get(INDEXED_DOC_STATS) or {}
    if document_is_indexed():
        name = stats.get("file_name") or st.session_state[CURRENT_FILE] or "Document"
        return "ready", ready_message(name)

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
        return "reading", reading_message(name, CLIENT_COPY["progress_prepare"])

    return "empty", CLIENT_COPY["doc_empty"]


def _render_dev_index_notes() -> None:
    """Developers get page, chunk, and index notes under the ready line."""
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


def render_open_sample_page() -> None:
    """Show page 1 when the sample document chip is open.

    Story: the chip under the header opens the first page of the sample.
    Steps: stop unless that chip is open, then paint page 1.
    Downstream: the document phase calls this after the status line.
    """
    if st.session_state.get(OPEN_PAGE_PREVIEW) != SAMPLE_PAGE_PREVIEW:
        return
    # Step 1: the bytes already cached for this session.
    pdf_bytes = st.session_state.get(UPLOADED_PDF_BYTES) or b""
    painted = painted_page(pdf_bytes, 1, "")
    if painted is None:
        st.caption("Could not open page 1 from the current PDF.")
        return
    # Step 2: the page, full width, under the header.
    st.image(painted.png, width="stretch")


def _toggle_sample_page() -> None:
    """Open or close page 1. on_click runs before the status line is painted."""
    current = st.session_state.get(OPEN_PAGE_PREVIEW)
    opened = None if current == SAMPLE_PAGE_PREVIEW else SAMPLE_PAGE_PREVIEW
    st.session_state[OPEN_PAGE_PREVIEW] = opened


def ready_message(name: str, pages: int | None = None) -> str:
    page_count = pages
    if page_count is None:
        stats = st.session_state.get(INDEXED_DOC_STATS) or {}
        page_count = int(stats.get("pages") or 0)
    if name == SAMPLE_NDA_NAME:
        return sample_document_line(page_count)
    pretty = human_document_name(name)
    if page_count:
        return CLIENT_COPY["doc_ready_named"].format(name=pretty, pages=page_count)
    return pretty


def reading_message(name: str, step: str) -> str:
    return CLIENT_COPY["doc_reading"].format(name=human_document_name(name), step=step)


def set_doc_status(kind: str, message: str) -> None:
    """Remember the single status line for this session."""
    st.session_state[DOC_STATUS] = kind if kind in _STATUS_KINDS else "empty"
    st.session_state[DOC_STATUS_DETAIL] = message


def document_is_indexed() -> bool:
    """True once this session has a searchable index."""
    return st.session_state[VECTOR_STORE] is not None


def _upload_in_flight(*, uploaded_file, resolved_upload: tuple[bytes, str] | None) -> bool:
    """True when we have file bytes but no searchable index yet."""
    if document_is_indexed():
        return False
    return (
        resolved_upload is not None
        or uploaded_file is not None
        or bool(st.session_state.get(UPLOADED_PDF_BYTES))
    )


def chat_input_placeholder(
    *,
    uploaded_file,
    resolved_upload: tuple[bytes, str] | None,
) -> str:
    """Tell the visitor whether they can ask, or still need to wait."""
    if document_is_indexed():
        return CLIENT_COPY["chat_ready"]
    if _upload_in_flight(uploaded_file=uploaded_file, resolved_upload=resolved_upload):
        return CLIENT_COPY["chat_indexing"]
    return CLIENT_COPY["chat_waiting"]


def chat_blocked_user_message(uploaded_file) -> str:
    """Explain why a question cannot run yet."""
    if document_is_indexed():
        return ""
    if uploaded_file is not None or st.session_state.get(UPLOADED_PDF_BYTES):
        return CLIENT_COPY["chat_blocked_indexing"]
    return CLIENT_COPY["chat_blocked_empty"]
