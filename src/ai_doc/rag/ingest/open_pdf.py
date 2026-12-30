"""Open a PDF with PDFium, from a path or from bytes.

Story: a bad file raises RuntimeError with a short message.
Steps: open with PdfDocument, wrap PdfiumError.
Downstream: page text, character boxes, and PNG render all open through this helper.
"""

from __future__ import annotations

from pathlib import Path

import pypdfium2 as pdfium


def _open_document(source: Path | bytes) -> pdfium.PdfDocument:
    """Open a PDF. Raise RuntimeError when PDFium cannot read it."""
    try:
        if isinstance(source, Path):
            return pdfium.PdfDocument(str(source))
        return pdfium.PdfDocument(source)
    except pdfium.PdfiumError as exc:
        if isinstance(source, Path):
            raise RuntimeError(f"Failed to open {source} as a PDF.") from exc
        raise RuntimeError("Failed to open PDF bytes as a PDF.") from exc
