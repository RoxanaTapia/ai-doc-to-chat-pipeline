"""Phase D, cite: the readable page in a sheet, with the full PDF only inside it."""

from __future__ import annotations

import base64

import streamlit as st

from document.preview import painted_page
from setup.session_keys import MESSAGES, OPEN_PAGE_PREVIEW, SAMPLE_PAGE_PREVIEW, UPLOADED_PDF_BYTES

from .answer_text import paired_turns, sources_the_answer_uses


def full_pdf_link(pdf_bytes: bytes) -> str:
    """A small link that opens the original PDF in a new tab."""
    encoded = base64.b64encode(pdf_bytes).decode("ascii")
    return (
        '<p class="app-pdf-link">'
        f'<a class="app-pdf-open" href="data:application/pdf;base64,{encoded}" '
        'target="_blank" rel="noopener noreferrer">Open the full PDF</a>'
        "</p>"
    )


def render_page_sheet() -> None:
    """The open page in a side sheet. The chat underneath does not move.

    Story: the PAGE badge, or the document chip, asks for one readable page.
    Steps: stop when nothing is open, then paint the close control, the page,
    and the full PDF link.
    Downstream: CSS pins this container to the side, or to the bottom on a phone.
    """
    found = _sheet_request()
    if found is None:
        return
    page_number, quote, answer = found
    pdf_bytes = st.session_state.get(UPLOADED_PDF_BYTES) or b""
    # Step 1: a fixed container. The chat stays where it was.
    with st.container(key="page_sheet"):
        st.markdown('<div class="app-sheet" hidden></div>', unsafe_allow_html=True)
        if st.button(
            "X",
            key="sheet_close",
            help="Close",
            on_click=_close_sheet,
        ):
            st.rerun()
        st.markdown(
            f'<p class="app-doc-page">Page {page_number}</p>',
            unsafe_allow_html=True,
        )
        # Step 2: the page at reading size, then the secondary PDF link.
        _paint_page(pdf_bytes, page_number, quote, answer)
        if pdf_bytes:
            st.markdown(full_pdf_link(pdf_bytes), unsafe_allow_html=True)


def _close_sheet() -> None:
    """Clear the open page. The button click reruns without leaving this tab."""
    st.session_state[OPEN_PAGE_PREVIEW] = None


def _sheet_request() -> tuple[object, str, str] | None:
    """The page, quote, and answer for the open sheet."""
    current = st.session_state.get(OPEN_PAGE_PREVIEW)
    if not current:
        return None
    if current == SAMPLE_PAGE_PREVIEW:
        return 1, "", ""
    for _user, assistant in paired_turns(st.session_state.get(MESSAGES) or []):
        answer = assistant.get("content") or ""
        shown = sources_the_answer_uses(assistant.get("sources") or [], answer)
        card_key = str(assistant.get("paint_id") or "")
        for index, source in enumerate(shown):
            preview = source.get("preview") or ""
            preview_id = f"{card_key}_{index}:{source.get('page')}:{preview[:40]}"
            if preview_id == current:
                return source.get("page"), str(preview), answer
    return None


def _paint_page(pdf_bytes: bytes, page_number: object, quote: str, answer: str) -> None:
    """The page image, with the passage marked when a quote is open."""
    painted = painted_page(pdf_bytes, page_number, quote, answer=answer)
    if painted is None:
        st.caption("Could not open that page from the current PDF.")
        return
    st.image(painted.png, use_container_width=True)
    ratio = painted.top_ratio
    if ratio is None:
        return
    st.markdown(
        f'<div class="app-page-anchor" data-highlight-top="{ratio:.4f}" hidden></div>',
        unsafe_allow_html=True,
    )
