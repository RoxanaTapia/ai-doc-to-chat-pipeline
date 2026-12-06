"""Ingest step: open the PDF, text per page, and OCR when a page has almost no text."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from langchain_core.documents import Document


def is_likely_scanned_page(text: str) -> bool:
    """Heuristic: very short extracted text suggests an image-only page."""
    return len((text or "").strip()) < 50


def ocr_page_text(page) -> tuple[str, str | None]:
    """Run Tesseract OCR on a PyMuPDF page.

    Args:
        page: A ``pymupdf.Page`` object.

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
        pix = page.get_pixmap(dpi=300)
        image = Image.open(io.BytesIO(pix.tobytes("png"))).convert("L")
        # Minimal preprocessing: simple thresholding helps many scanned contracts.
        image = image.point(lambda x: 0 if x < 180 else 255, mode="1")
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
    page_docs: list[Document]
    preview_text: str
    scanned_pages_detected: int
    ocr_pages_attempted: int
    ocr_pages_used: int
    ocr_warning: str | None


def extract_pdf(path: Path, *, enable_ocr: bool) -> ExtractedPdf:
    """Read a PDF into one Document per page. Page numbers stay on metadata."""
    doc = pymupdf.open(str(path))
    page_docs: list[Document] = []
    preview_parts: list[str] = []
    scanned_pages_detected = 0
    ocr_pages_attempted = 0
    ocr_pages_used = 0
    ocr_warning: str | None = None

    try:
        for page_num, page in enumerate(doc, start=1):
            page_text = page.get_text("text") or ""
            final_page_text = page_text
            if enable_ocr and is_likely_scanned_page(page_text):
                scanned_pages_detected += 1
                ocr_pages_attempted += 1
                ocr_text, ocr_error = ocr_page_text(page)
                if ocr_error and ocr_warning is None:
                    ocr_warning = ocr_error
                if ocr_text:
                    final_page_text = ocr_text
                    ocr_pages_used += 1
            preview_parts.append(f"\n--- Page {page_num} ---\n{final_page_text}\n")
            page_docs.append(Document(page_content=final_page_text, metadata={"page": page_num}))
    finally:
        doc.close()

    return ExtractedPdf(
        page_docs=page_docs,
        preview_text="".join(preview_parts),
        scanned_pages_detected=scanned_pages_detected,
        ocr_pages_attempted=ocr_pages_attempted,
        ocr_pages_used=ocr_pages_used,
        ocr_warning=ocr_warning,
    )
