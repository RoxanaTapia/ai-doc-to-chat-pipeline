"""Ingest step: open the PDF, text per page, and OCR when a page has almost no text."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

from ai_doc.chunking.chunk import Chunk
from ai_doc.ingest.page_png import render_page_png
from ai_doc.ingest.page_text import read_page_texts

# 300 dpi. A PDF point is 1/72 inch, which is the scale the renderer uses.
_OCR_SCALE = 300 / 72


def is_likely_scanned_page(text: str) -> bool:
    """Heuristic: very short extracted text suggests an image-only page."""
    return len((text or "").strip()) < 50


def ocr_page_text(page_png: bytes) -> tuple[str, str | None]:
    """Run Tesseract on a rendered page.

    Story: a scanned page has no text layer, so the image is the source.
    Steps: open the PNG, threshold it, read it with Tesseract.
    Downstream: extract_pdf uses this text when the page was almost empty.

    Returns:
        ``(ocr_text, error_message)``. ``error_message`` is ``None`` on success.
    """
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return "", (
            "OCR dependencies not installed (requires pytesseract + pillow + system tesseract)."
        )

    try:
        image = Image.open(io.BytesIO(page_png)).convert("L")
        # Minimal preprocessing: simple thresholding helps many scanned contracts.
        image = image.point(lambda pixel: 0 if pixel < 180 else 255, mode="1")
        ocr_text = pytesseract.image_to_string(image, lang="eng", config="--psm 6").strip()
        return ocr_text, None
    except (OSError, RuntimeError, ValueError) as exc:
        return "", f"OCR failed on page: {exc}"


def page_text_counts(page_docs) -> tuple[int, int]:
    """Return (pages with text, pages with none) from extracted page documents."""
    text_pages = 0
    blank_pages = 0
    for doc in page_docs or []:
        if (getattr(doc, "page_content", None) or "").strip():
            text_pages += 1
        else:
            blank_pages += 1
    return text_pages, blank_pages


@dataclass(frozen=True)
class ExtractedPdf:
    page_docs: list[Chunk]
    preview_text: str
    scanned_pages_detected: int
    ocr_pages_attempted: int
    ocr_pages_used: int
    ocr_warning: str | None


def extract_pdf(path: Path, *, enable_ocr: bool) -> ExtractedPdf:
    """Read a PDF into one Chunk per page. Page numbers stay on metadata.

    Story: each page keeps its number so the answer can point at it.
    Steps: read the text, OCR a page that is almost empty, store one chunk.
    Downstream: chunk_pages splits these page chunks.
    """
    # Step 1: text of every page. A bad file raises RuntimeError.
    page_texts = read_page_texts(path)
    page_docs: list[Chunk] = []
    preview_parts: list[str] = []
    scanned_pages_detected = 0
    ocr_pages_attempted = 0
    ocr_pages_used = 0
    ocr_warning: str | None = None

    for page_num, page_text in enumerate(page_texts, start=1):
        # Step 2: OCR when the text layer is almost empty.
        final_page_text = page_text
        if enable_ocr and is_likely_scanned_page(page_text):
            scanned_pages_detected += 1
            ocr_pages_attempted += 1
            page_png = render_page_png(path, page_num - 1, scale=_OCR_SCALE) or b""
            ocr_text, ocr_error = ocr_page_text(page_png)
            if ocr_error and ocr_warning is None:
                ocr_warning = ocr_error
            if ocr_text:
                final_page_text = ocr_text
                ocr_pages_used += 1
        # Step 3: one chunk per page, with the page number on metadata.
        preview_parts.append(f"\n--- Page {page_num} ---\n{final_page_text}\n")
        page_docs.append(Chunk(page_content=final_page_text, metadata={"page": page_num}))

    return ExtractedPdf(
        page_docs=page_docs,
        preview_text="".join(preview_parts),
        scanned_pages_detected=scanned_pages_detected,
        ocr_pages_attempted=ocr_pages_attempted,
        ocr_pages_used=ocr_pages_used,
        ocr_warning=ocr_warning,
    )
