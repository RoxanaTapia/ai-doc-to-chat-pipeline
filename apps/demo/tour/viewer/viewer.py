"""Tour, viewer: the sample PDF in a pane the visitor can scroll and zoom."""

from __future__ import annotations

import html

import streamlit as st

from setup.session_keys import (
    CITED_PAGE_ANSWER,
    CITED_PAGE_NUMBER,
    CITED_PAGE_QUOTE,
    HIGHLIGHT_CLEARED,
    INDEXED_DOC_STATS,
    PAGE_CHECKED,
    UPLOADED_PDF_BYTES,
)
from tour.copy.page_copy import SAMPLE_DOCUMENT_TITLE
from tour.viewer.preview import painted_page


@st.fragment(key="doc_viewer")
def render_pdf_viewer(*, note: str | None = None) -> None:
    """Every page of the sample, with zoom controls and the open passage marked.

    Story: the document stays on the left so a page badge does not jump the chat.
    Steps: the title and Open PDF, then each page, with the cited one highlighted.
    Downstream: the browser script scrolls this pane and scales it.
    """
    pdf_bytes = st.session_state.get(UPLOADED_PDF_BYTES) or b""
    stats = st.session_state.get(INDEXED_DOC_STATS) or {}
    count = int(stats.get("pages") or 0) or 3
    # Step 1: title, then only the controls that scroll or zoom.
    _paint_viewer_title(note=note, pages=count if pdf_bytes else 0)
    if not pdf_bytes:
        return
    page_number, quote, answer = _open_passage()
    # Step 2: one image per page. The cited page carries the highlight.
    with st.container(key="pdf_scroll"):
        for number in range(1, count + 1):
            quote_for_page = quote if number == page_number else ""
            answer_for_page = answer if number == page_number else ""
            painted = painted_page(
                pdf_bytes,
                number,
                quote_for_page,
                answer=answer_for_page,
                scale=1.35,
            )
            cited = " is-cited" if number == page_number else ""
            st.markdown(
                f'<div class="app-viewer__page{cited}" data-pdf-page="{number}"></div>',
                unsafe_allow_html=True,
            )
            if painted is None:
                st.caption(f"Page {number}")
                continue
            st.image(painted.png, width="stretch")


def _paint_viewer_title(*, note: str | None, pages: int) -> None:
    """Title row, then page and zoom controls that the page script handles."""
    note_html = ""
    if note:
        note_html = f'<p class="app-search-note">{html.escape(note)}</p>'
    tools = ""
    if pages:
        tools = (
            '<div class="app-viewer-tools">'
            f'<span class="app-viewer-page" data-viewer-page-label>1 / {pages}</span>'
            '<button type="button" data-viewer-move="prev" aria-label="Previous page">‹</button>'
            '<button type="button" data-viewer-move="next" aria-label="Next page">›</button>'
            '<span class="app-viewer-tools__gap"></span>'
            '<button type="button" data-viewer-zoom="out" aria-label="Zoom out">−</button>'
            '<span class="app-viewer-zoom" data-viewer-zoom-label>100%</span>'
            '<button type="button" data-viewer-zoom="in" aria-label="Zoom in">+</button>'
            "</div>"
        )
    st.markdown(
        '<div class="app-pane" hidden></div>'
        '<div class="app-pane__head app-doc-flat">'
        '<span class="app-doc-head__mark" aria-hidden="true">'
        '<svg viewBox="0 0 24 24" width="18" height="18">'
        '<path fill="none" stroke="currentColor" stroke-width="1.6" '
        'd="M7 3.5h6.5L18 8v11.2a1.3 1.3 0 0 1-1.3 1.3H7.3'
        'A1.3 1.3 0 0 1 6 19.2V4.8A1.3 1.3 0 0 1 7.3 3.5z"/>'
        '<path fill="none" stroke="currentColor" stroke-width="1.6" d="M13.2 3.8V8H17.4"/>'
        "</svg></span>"
        f'<p class="app-doc-flat__title">{html.escape(SAMPLE_DOCUMENT_TITLE)}</p>'
        f"</div>{tools}{note_html}",
        unsafe_allow_html=True,
    )


def _open_passage() -> tuple[int | None, str, str]:
    """The cited page, when a badge is open. That also checks the page step."""
    from tour.answer.proof_panel import _sheet_request

    found = _sheet_request()
    if found is None:
        if st.session_state.get(HIGHLIGHT_CLEARED):
            return None, "", ""
        number = st.session_state.get(CITED_PAGE_NUMBER)
        quote = str(st.session_state.get(CITED_PAGE_QUOTE) or "")
        if not number:
            return None, "", ""
        try:
            return int(number), quote, str(st.session_state.get(CITED_PAGE_ANSWER) or "")
        except (TypeError, ValueError):
            return None, "", ""
    page_number, quote, answer = found
    if quote:
        st.session_state[PAGE_CHECKED] = True
    try:
        number = int(page_number)
    except (TypeError, ValueError):
        number = None
    return number, quote, answer
