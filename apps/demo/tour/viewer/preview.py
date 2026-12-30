"""Tour, viewer: render a PDF page with the cited passage highlighted.

Story: the source chip opens the page with the passage marked.
Steps: render the page, search the quote once, multiply a yellow marker on top.
Downstream: the viewer and the sources panel show the PNG and scroll to the marker.
"""

from __future__ import annotations

import io

from PIL import Image, ImageChops, ImageDraw

from ai_doc.rag.ingest.pdfium import render_page_png
from tour.viewer.boxes import HighlightRect, PaintedPage, page_index
from tour.viewer.marks import search_page, top_ratio

# Yellow marker. Multiply keeps the text readable.
_HIGHLIGHT_RGB = (255, 234, 114)


def _paint_highlights(png: bytes, rects: list[HighlightRect], *, scale: float) -> bytes:
    """Multiply a yellow marker onto the page so the text stays dark."""
    image = Image.open(io.BytesIO(png)).convert("RGB")
    overlay = Image.new("RGB", image.size, (255, 255, 255))
    draw = ImageDraw.Draw(overlay)
    for rect in rects:
        draw.rectangle(
            (
                int(rect.x0 * scale),
                int(rect.y0 * scale),
                int(rect.x1 * scale),
                int(rect.y1 * scale),
            ),
            fill=_HIGHLIGHT_RGB,
        )
    painted = ImageChops.multiply(image, overlay)
    buffer = io.BytesIO()
    painted.save(buffer, format="PNG")
    return buffer.getvalue()


def painted_page(
    pdf_bytes: bytes,
    page_number: object,
    quote: str,
    *,
    answer: str = "",
    scale: float = 1.6,
) -> PaintedPage | None:
    """PNG of the page with the quote marked, plus the scroll ratio.

    Story: the source chip opens the page with the passage marked.
    Steps: render the page, search the quote once, multiply a yellow marker on top.
    Downstream: the sources panel shows the PNG and scrolls to the marker.
    """
    if not pdf_bytes:
        return None
    index = page_index(page_number)
    if index is None:
        return None
    # Step 1: the page image. A missing page stops here.
    png = render_page_png(pdf_bytes, index, scale=scale)
    if png is None:
        return None
    # Step 2: one load of the characters, then one search for the quote.
    found = search_page(pdf_bytes=pdf_bytes, page_number=page_number, quote=quote, answer=answer)
    if found is None or not found.rects:
        return PaintedPage(png=png, top_ratio=None)
    # Step 3: paint the marker without covering the glyphs.
    return PaintedPage(
        png=_paint_highlights(png, found.rects, scale=scale),
        top_ratio=top_ratio(found),
    )


def render_highlighted_page(
    pdf_bytes: bytes,
    page_number: object,
    quote: str,
    *,
    scale: float = 1.6,
) -> bytes | None:
    """PNG of ``page_number`` with ``quote`` highlighted, or None if the page is missing.

    Story: the source chip opens the page with the passage marked.
    Steps: render the page, find the quote, multiply a yellow marker on top.
    Downstream: the sources panel shows the PNG and scrolls to the marker.
    """
    painted = painted_page(pdf_bytes, page_number, quote, scale=scale)
    if painted is None:
        return None
    return painted.png
