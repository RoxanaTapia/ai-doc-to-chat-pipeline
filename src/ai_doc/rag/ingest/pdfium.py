"""Read and render PDF pages with pypdfium2.

The lock lives in pdfium_lock.py. Page text lives in page_text.py.
Character boxes live in page_chars.py. PNG render lives in page_png.py.
"""

from ai_doc.rag.ingest.open_pdf import _open_document
from ai_doc.rag.ingest.page_chars import (
    CharBox,
    PageChars,
    _chars_on_page,
    _page_chars,
    read_page_chars,
)
from ai_doc.rag.ingest.page_png import _render_png, render_page_png
from ai_doc.rag.ingest.page_text import _page_text, read_page_texts
from ai_doc.rag.ingest.pdfium_lock import _PDFIUM_LOCK, T, run_pdfium

__all__ = [
    "CharBox",
    "PageChars",
    "T",
    "_PDFIUM_LOCK",
    "_chars_on_page",
    "_open_document",
    "_page_chars",
    "_page_text",
    "_render_png",
    "read_page_chars",
    "read_page_texts",
    "render_page_png",
    "run_pdfium",
]
