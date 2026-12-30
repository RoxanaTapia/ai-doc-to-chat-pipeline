"""Document: the one status line that tells the visitor when they can ask.

Empty, reading, ready, answering, and error all paint in this one slot.
The sample uses its human title. Other files use a readable name.
"""

from __future__ import annotations

import html

import streamlit as st

from ai_doc.rag.index.sample import SAMPLE_NDA_NAME
from setup.session import (
    CURRENT_FILE,
    DOC_STATUS,
    DOC_STATUS_DETAIL,
    INDEXED_DOC_STATS,
    LAST_GENERATION_ERROR,
    UPLOADED_PDF_BYTES,
    UPLOADED_PDF_NAME,
    VECTOR_STORE,
)
from tour.copy.pick_sentence import human_document_name, sample_document_line
from tour.copy.sentences import CLIENT_COPY, SAMPLE_DOCUMENT_TITLE

_STATUS_KINDS = frozenset({"empty", "reading", "ready", "answering", "error"})


def paint_status(slot, kind: str, message: str) -> None:
    """Draw the one status pill and remember it.

    The sample document uses a card with its human title, never the filename.

    Story: the visitor sees one line, never a stack of progress notes.
    Steps: remember the line, then paint it in the slot.
    Downstream: Ask reads the ready kind before it turns the box on.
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


def render_document_status(
    *,
    uploaded_file,
    resolved_upload: tuple[bytes, str] | None,
    slot=None,
):
    """Show one status line so the visitor knows when they can ask.

    Story: the line follows the session, not a second spinner.
    Steps: pick the kind and the sentence, then paint them.
    Downstream: the tour keeps this slot for the answering line.
    """
    # Step 1: empty, reading, ready, answering, or error.
    kind, message = _derive_document_status(
        uploaded_file=uploaded_file,
        resolved_upload=resolved_upload,
    )
    # Step 2: paint that one line.
    target = slot if slot is not None else st.empty()
    paint_status(target, kind, message)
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
