"""Render one PDF page to PNG bytes.

Story: OCR and the page preview both need a raster of the page.
Steps: open the PDF, render, return PNG bytes.
Downstream: Tesseract reads the OCR image. The preview paints on the PNG.
"""

from __future__ import annotations

import io
from pathlib import Path

from ai_doc.rag.ingest.open_pdf import _open_document
from ai_doc.rag.ingest.pdfium_lock import run_pdfium


def _render_png(source: Path | bytes, page_index: int, *, scale: float) -> bytes | None:
    """Render one page to PNG bytes."""
    document = _open_document(source)
    try:
        if page_index < 0 or page_index >= len(document):
            return None
        page = document[page_index]
        try:
            bitmap = page.render(scale=scale, fill_color=(255, 255, 255, 255))
            try:
                image = bitmap.to_pil().convert("RGB")
                buffer = io.BytesIO()
                image.save(buffer, format="PNG")
                return buffer.getvalue()
            finally:
                bitmap.close()
        finally:
            page.close()
    finally:
        document.close()


def render_page_png(source: Path | bytes, page_index: int, *, scale: float) -> bytes | None:
    """PNG of one page, or None when that page is missing.

    Story: OCR and the page preview both need a raster of the page.
    Steps: open the PDF under the lock, render, return PNG bytes.
    Downstream: Tesseract reads the OCR image. The preview paints on the PNG.
    """

    def job() -> bytes | None:
        return _render_png(source, page_index, scale=scale)

    return run_pdfium(job)
