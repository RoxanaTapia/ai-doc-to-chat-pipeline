"""Phase B, document: the sample PDF in a pane the visitor can scroll and zoom."""

from __future__ import annotations

import html

import streamlit as st

from document.preview import painted_page
from setup.session_keys import INDEXED_DOC_STATS, PAGE_CHECKED, UPLOADED_PDF_BYTES
from shared.page_chrome import open_pdf_anchor
from shared.page_copy import CLIENT_COPY, SAMPLE_DOCUMENT_TITLE


def render_pdf_viewer(*, caption: str | None = None, note: str | None = None) -> None:
    """Every page of the sample, with zoom controls and the open passage marked.

    Story: the document stays on the left so a page badge does not jump the chat.
    Steps: the title and Open PDF, then each page, with the cited one highlighted.
    Downstream: the browser script scrolls this pane and scales it.
    """
    pdf_bytes = st.session_state.get(UPLOADED_PDF_BYTES) or b""
    # Step 1: the title on one line, and a small Open PDF link.
    _paint_viewer_title(pdf_bytes, caption=caption, note=note)
    if not pdf_bytes:
        return
    page_number, quote, answer = _open_passage()
    stats = st.session_state.get(INDEXED_DOC_STATS) or {}
    count = int(stats.get("pages") or 0) or 3
    st.markdown(
        '<div class="app-viewer-tools">'
        '<button type="button" data-viewer-zoom="out" aria-label="Zoom out">−</button>'
        '<button type="button" data-viewer-zoom="in" aria-label="Zoom in">+</button>'
        "</div>",
        unsafe_allow_html=True,
    )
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


def _paint_viewer_title(pdf_bytes: bytes, *, caption: str | None, note: str | None) -> None:
    """The sample name and a small Open PDF link above the pages."""
    link = ""
    if pdf_bytes:
        link = f'<p class="app-pdf-link">{open_pdf_anchor(pdf_bytes, CLIENT_COPY["open_pdf"])}</p>'
    extra = ""
    if caption:
        extra += f'<p class="app-doc-caption">{html.escape(caption)}</p>'
    if note:
        extra += f'<p class="app-search-note">{html.escape(note)}</p>'
    st.markdown(
        '<div class="app-doc-flat">'
        f'<p class="app-doc-flat__title">{html.escape(SAMPLE_DOCUMENT_TITLE)}</p>'
        f"{link}</div>{extra}",
        unsafe_allow_html=True,
    )


def _open_passage() -> tuple[int | None, str, str]:
    """The cited page, when a badge is open. That also checks the page step."""
    from answer.cite.proof_panel import _sheet_request

    found = _sheet_request()
    if found is None:
        if st.session_state.get("highlight_cleared"):
            return None, "", ""
        number = st.session_state.get("cited_page_number")
        quote = str(st.session_state.get("cited_page_quote") or "")
        if not number:
            return None, "", ""
        try:
            return int(number), quote, ""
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
