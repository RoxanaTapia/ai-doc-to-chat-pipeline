"""Index one PDF: ingest the pages, chunk them, then build the search index.

Story: a PDF becomes chunks and a FAISS index the query side can search.
Steps: ingest, chunk, index.
Downstream: the demo stores the result; retrieve searches it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ai_doc.chunking.chunk import Chunk
from ai_doc.chunking.sections import chunk_pages
from ai_doc.index.faiss_store import FaissVectorStore
from ai_doc.index.sample import build_faiss_index
from ai_doc.ingest.pages import extract_pdf, page_text_counts


@dataclass(frozen=True)
class IndexedPdf:
    """Chunks, the FAISS index, and the page counts the demo stats line shows."""

    chunks: list[Chunk]
    vector_store: FaissVectorStore | None
    page_docs: list[Chunk]
    char_count: int
    text_pages: int
    blank_pages: int


def build_index(
    pdf: Path,
    *,
    enable_ocr: bool,
    chunk_size: int,
    chunk_overlap: int,
    split_on_legal_headers: bool,
    embedding_model: str,
    on_step: Callable[[str], None] | None = None,
) -> IndexedPdf:
    """Read one PDF into chunks and a FAISS index.

    Story: indexing is three steps a reader can follow in this function.
    Steps: ingest the pages, chunk them, then index the chunks.
    Downstream: an empty chunk list leaves ``vector_store`` unset, so the
    caller can report that the file has no text.
    """
    # Step 1: ingest. Read the PDF pages.
    _tell(on_step, "ingest")
    extracted = extract_pdf(pdf, enable_ocr=enable_ocr)
    text_pages, blank_pages = page_text_counts(extracted.page_docs)
    char_count = len(extracted.preview_text.strip())

    # Step 2: chunk. Split those pages with the caller's settings.
    _tell(on_step, "chunk")
    chunks = chunk_pages(
        extracted.page_docs,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        split_on_legal_headers=split_on_legal_headers,
    )
    _tell(on_step, "embed")

    # Step 3: index. Embed the chunks, or stop when the file has no text.
    if not chunks:
        return IndexedPdf(
            chunks=[],
            vector_store=None,
            page_docs=extracted.page_docs,
            char_count=char_count,
            text_pages=text_pages,
            blank_pages=blank_pages,
        )
    _tell(on_step, "index")
    vector_store = build_faiss_index(chunks, embedding_model)
    return IndexedPdf(
        chunks=chunks,
        vector_store=vector_store,
        page_docs=extracted.page_docs,
        char_count=char_count,
        text_pages=text_pages,
        blank_pages=blank_pages,
    )


def _tell(on_step: Callable[[str], None] | None, step: str) -> None:
    """Notify the caller that a named indexing step is starting."""
    if on_step is not None:
        on_step(step)
