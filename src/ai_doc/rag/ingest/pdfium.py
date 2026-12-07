"""Read and render PDF pages with pypdfium2.

Story: PDFium is not thread-safe, and Streamlit runs each session in a thread.
Steps: one process-wide lock wraps every pypdfium2 call in this module.
Downstream: ingest reads page text and OCR images. The demo preview reads
character boxes and a page PNG.
"""

from __future__ import annotations

import io
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import pypdfium2 as pdfium

T = TypeVar("T")

_PDFIUM_LOCK = threading.Lock()


@dataclass(frozen=True)
class CharBox:
    """One character, in PDF points, with the origin at the top left."""

    x0: float
    y0: float
    x1: float
    y1: float
    line: int


@dataclass(frozen=True)
class PageChars:
    """Characters on one page, in reading order, aligned with ``text``."""

    width: float
    height: float
    text: str
    chars: tuple[CharBox | None, ...]


def run_pdfium(job: Callable[[], T]) -> T:
    """Run one PDFium job while no other thread uses the library.

    Story: two threads in PDFium at once can crash or corrupt memory.
    Steps: take the process-wide lock, run the job, release the lock.
    Downstream: every public function in this module calls this helper.

    Call the public functions from outside a job. The lock is not re-entrant,
    and the job returns before the lock is released.
    """
    # Step 1: one lock for the whole process.
    with _PDFIUM_LOCK:
        # Step 2: the job closes every PDFium object before it returns.
        return job()


def read_page_texts(path: Path) -> list[str]:
    """Plain text of each page, in order.

    Story: ingest keeps one text source per page.
    Steps: open the file under the lock, read each page, close the document.
    Downstream: extract_pdf runs OCR when a page is almost empty.
    """

    def job() -> list[str]:
        # Step 1: a bad file raises RuntimeError with the path in the message.
        document = _open_document(path)
        try:
            # Step 2: one string per page, with newline line breaks.
            return [_page_text(document, index) for index in range(len(document))]
        finally:
            document.close()

    return run_pdfium(job)


def read_page_chars(pdf_bytes: bytes, page_index: int) -> PageChars | None:
    """Character boxes for one page, or None when that page is missing.

    Story: the preview highlights a quote by the boxes of its characters.
    Steps: open the bytes under the lock, read one page, close the document.
    Downstream: highlight rectangles are built from these boxes.
    """

    def job() -> PageChars | None:
        return _page_chars(pdf_bytes, page_index)

    return run_pdfium(job)


def render_page_png(source: Path | bytes, page_index: int, *, scale: float) -> bytes | None:
    """PNG of one page, or None when that page is missing.

    Story: OCR and the page preview both need a raster of the page.
    Steps: open the PDF under the lock, render, return PNG bytes.
    Downstream: Tesseract reads the OCR image. The preview paints on the PNG.
    """

    def job() -> bytes | None:
        return _render_png(source, page_index, scale=scale)

    return run_pdfium(job)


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


def _page_text(document: pdfium.PdfDocument, index: int) -> str:
    """Text of one page. Line breaks are newlines, not carriage returns."""
    page = document[index]
    try:
        textpage = page.get_textpage()
        try:
            raw = textpage.get_text_bounded() or ""
        finally:
            textpage.close()
    finally:
        page.close()
    return raw.replace("\r\n", "\n").replace("\r", "\n")


def _page_chars(pdf_bytes: bytes, page_index: int) -> PageChars | None:
    """Character boxes for one page. None when the index is past the end."""
    document = _open_document(pdf_bytes)
    try:
        if page_index < 0 or page_index >= len(document):
            return None
        page = document[page_index]
        try:
            return _chars_on_page(page)
        finally:
            page.close()
    finally:
        document.close()


def _chars_on_page(page: pdfium.PdfPage) -> PageChars:
    """Walk the text page. A carriage return in front of a line feed is one break."""
    width, height = page.get_size()
    textpage = page.get_textpage()
    try:
        count = textpage.count_chars()
        pieces: list[str] = []
        boxes: list[CharBox | None] = []
        line = 0
        index = 0
        while index < count:
            character = textpage.get_text_range(index, 1)
            # Step 1: CRLF is one line break. Keep the line feed only.
            if character == "\r":
                follows = textpage.get_text_range(index + 1, 1) if index + 1 < count else ""
                if follows == "\n":
                    index += 1
                    continue
                character = "\n"
            if character == "\n":
                line += 1
                pieces.append("\n")
                boxes.append(None)
                index += 1
                continue
            # Step 2: loose boxes cover the font, not only the ink.
            left, bottom, right, top = textpage.get_charbox(index, loose=True)
            pieces.append(character)
            if character.isspace():
                boxes.append(None)
            else:
                boxes.append(
                    CharBox(
                        x0=float(left),
                        y0=float(height - top),
                        x1=float(right),
                        y1=float(height - bottom),
                        line=line,
                    )
                )
            index += 1
        return PageChars(
            width=float(width),
            height=float(height),
            text="".join(pieces),
            chars=tuple(boxes),
        )
    finally:
        textpage.close()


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
