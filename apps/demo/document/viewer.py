"""Phase B, document: any page of the open PDF, with thumbnails and a full-file link."""

from __future__ import annotations

import base64
import io

import streamlit as st
from PIL import Image, ImageDraw

from document.preview import count_pages, render_page_png
from setup.session_keys import DOC_PAGE, OPEN_PAGE_PREVIEW, SAMPLE_PAGE_PREVIEW, UPLOADED_PDF_BYTES

# Thumbnails stay small. The open page uses the preview scale.
_THUMB_SCALE = 0.22
_PAGE_SCALE = 1.35
_OUTLINE = (157, 23, 77)


def render_document_viewer() -> None:
    """Open the original document on the page the visitor picked.

    Story: the document chip is a way to check the file, on any page.
    Steps: stop unless that chip is open, paint the page, then the link
    and the thumbnail strip.
    Downstream: the document phase calls this after the status line.
    """
    if st.session_state.get(OPEN_PAGE_PREVIEW) != SAMPLE_PAGE_PREVIEW:
        return
    # Step 1: the bytes already cached for this session.
    pdf_bytes = st.session_state.get(UPLOADED_PDF_BYTES) or b""
    total = count_pages(pdf_bytes)
    if total <= 0:
        st.caption("Could not open that document.")
        return
    # Step 2: the page, then the full PDF, then the strip.
    current = _current_page(total)
    _paint_page(pdf_bytes, current)
    st.markdown(full_pdf_link(pdf_bytes), unsafe_allow_html=True)
    _paint_thumbnails(pdf_bytes, total, current)


def full_pdf_link(pdf_bytes: bytes) -> str:
    """A link that opens the original PDF in a new tab."""
    encoded = base64.b64encode(pdf_bytes).decode("ascii")
    return (
        '<p class="app-pdf-link">'
        f'<a href="data:application/pdf;base64,{encoded}" '
        'target="_blank" rel="noopener noreferrer">Open the full PDF</a>'
        "</p>"
    )


def outline_thumbnail(png: bytes) -> bytes:
    """Draw the current-page outline onto a thumbnail."""
    image = Image.open(io.BytesIO(png)).convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size
    inset = 3
    draw.rectangle(
        (inset, inset, width - 1 - inset, height - 1 - inset),
        outline=_OUTLINE,
        width=4,
    )
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _current_page(total: int) -> int:
    """1-based page, kept inside the document."""
    try:
        page = int(st.session_state.get(DOC_PAGE) or 1)
    except (TypeError, ValueError):
        page = 1
    page = max(1, min(total, page))
    st.session_state[DOC_PAGE] = page
    return page


def _paint_page(pdf_bytes: bytes, page_number: int) -> None:
    """The open page, full width, with no passage marker."""
    png = render_page_png(pdf_bytes, page_number - 1, scale=_PAGE_SCALE)
    if png is None:
        st.caption("Could not open that page from the current PDF.")
        return
    st.markdown(
        f'<p class="app-doc-page">Page {page_number}</p>',
        unsafe_allow_html=True,
    )
    st.image(png, use_container_width=True)


def _paint_thumbnails(pdf_bytes: bytes, total: int, current: int) -> None:
    """One thumbnail per page. The open page is outlined."""
    st.markdown('<p class="app-thumbs-label">Pages</p>', unsafe_allow_html=True)
    per_row = 6
    for start in range(1, total + 1, per_row):
        numbers = list(range(start, min(total, start + per_row - 1) + 1))
        columns = st.columns(len(numbers))
        for column, number in zip(columns, numbers, strict=True):
            with column:
                _paint_thumb(pdf_bytes, number, current=number == current)


def _paint_thumb(pdf_bytes: bytes, number: int, *, current: bool) -> None:
    """One page cell: the image, then a button that opens that page."""
    png = render_page_png(pdf_bytes, number - 1, scale=_THUMB_SCALE)
    mark = "app-thumb app-thumb--current" if current else "app-thumb"
    st.markdown(f'<div class="{mark}" hidden></div>', unsafe_allow_html=True)
    if png is not None:
        shown = outline_thumbnail(png) if current else png
        st.image(shown, use_container_width=True)
    if st.button(
        f"Page {number}",
        key=f"doc_thumb_{number}",
        help=f"Open page {number}.",
        on_click=_select_page,
        args=(number,),
    ):
        st.rerun()


def _select_page(number: int) -> None:
    """Remember the page the thumbnail asked for."""
    st.session_state[DOC_PAGE] = number
