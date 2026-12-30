"""Read character boxes for one PDF page.

Story: the preview highlights a quote by the boxes of its characters.
Steps: open the bytes, walk the text page, keep a box for each non-space character.
Downstream: highlight rectangles are built from these boxes.
"""

from __future__ import annotations

from dataclasses import dataclass

import pypdfium2 as pdfium

from ai_doc.rag.ingest.open_pdf import _open_document
from ai_doc.rag.ingest.pdfium_lock import run_pdfium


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


def read_page_chars(pdf_bytes: bytes, page_index: int) -> PageChars | None:
    """Character boxes for one page, or None when that page is missing.

    Story: the preview highlights a quote by the boxes of its characters.
    Steps: open the bytes under the lock, read one page, close the document.
    Downstream: highlight rectangles are built from these boxes.
    """

    def job() -> PageChars | None:
        return _page_chars(pdf_bytes, page_index)

    return run_pdfium(job)
