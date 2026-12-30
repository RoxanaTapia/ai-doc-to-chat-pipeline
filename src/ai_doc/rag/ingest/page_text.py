"""Read plain text of each PDF page.

Story: ingest keeps one text source per page.
Steps: open the file, read each page, close the document.
Downstream: extract_pdf runs OCR when a page is almost empty.
"""

from __future__ import annotations

from pathlib import Path

import pypdfium2 as pdfium

from ai_doc.rag.ingest.open_pdf import _open_document
from ai_doc.rag.ingest.pdfium_lock import run_pdfium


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
