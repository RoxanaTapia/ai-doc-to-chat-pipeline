"""Split each page at its section headers, then into overlapping windows.

Story: each page or section becomes windows of chunk_size characters.
Steps: optional header split, then split_text, then section tags.
Downstream: index embeds these chunks.

Header scan lives in headers.py. Bleed peel lives in bleed.py.
Section split lives in header_split.py. Tags live in annotate.py.
The page cap lives in page_cap.py.
"""

from __future__ import annotations

from ai_doc.rag.chunking.annotate import (
    _section_from_chunk_start,
    annotate_chunk_sections,
    dominant_section_in_chunk,
    section_at_offset,
    section_spans_in_chunk,
)

# Bleed regex lived on this module before the split.
from ai_doc.rag.chunking.bleed import _NOTE_FOR_RE as _NOTE_FOR_RE
from ai_doc.rag.chunking.bleed import _is_bleed_line, _peel_trailing_bleed
from ai_doc.rag.chunking.chunk import Chunk
from ai_doc.rag.chunking.header_split import split_documents_by_legal_headers
from ai_doc.rag.chunking.headers import (
    _INTERROGATIVE_START_RE,
    _NUMBERED_LINE_RE,
    _SKIP_TITLE_PREFIXES,
    _TOC_LEADER_RE,
    NUMBERED_CLAUSE_RE,
    SECTION_LABEL_RE,
    TITLE_LINE_HEADER_RE,
    _looks_like_faq_question,
    _looks_like_toc_entry,
    _valid_numbered_header,
    _valid_title_header,
    find_legal_headers,
    find_section_headers,
    slugify_title,
)
from ai_doc.rag.chunking.page_cap import limit_chunks_per_page
from ai_doc.rag.chunking.windows import split_text

__all__ = [
    "NUMBERED_CLAUSE_RE",
    "SECTION_LABEL_RE",
    "TITLE_LINE_HEADER_RE",
    "_INTERROGATIVE_START_RE",
    "_NOTE_FOR_RE",
    "_NUMBERED_LINE_RE",
    "_SKIP_TITLE_PREFIXES",
    "_TOC_LEADER_RE",
    "_is_bleed_line",
    "_looks_like_faq_question",
    "_looks_like_toc_entry",
    "_peel_trailing_bleed",
    "_section_from_chunk_start",
    "_valid_numbered_header",
    "_valid_title_header",
    "annotate_chunk_sections",
    "chunk_pages",
    "dominant_section_in_chunk",
    "find_legal_headers",
    "find_section_headers",
    "limit_chunks_per_page",
    "section_at_offset",
    "section_spans_in_chunk",
    "slugify_title",
    "split_documents_by_legal_headers",
]


def chunk_pages(
    page_docs: list[Chunk],
    *,
    chunk_size: int,
    chunk_overlap: int,
    split_on_legal_headers: bool,
) -> list[Chunk]:
    """Split page documents at headers, then into overlapping windows.

    Story: each page or section becomes windows of chunk_size characters.
    Steps: optional header split, then split_text, then section tags.
    Downstream: index.py embeds these chunks.
    """
    # Step 1: optional header split, still on our Chunk type.
    docs_to_split = (
        split_documents_by_legal_headers(page_docs) if split_on_legal_headers else page_docs
    )
    # Step 2: overlapping windows. Copy metadata so start_index stays on the new chunk.
    chunks: list[Chunk] = []
    for doc in docs_to_split:
        for window in split_text(
            doc.page_content,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        ):
            metadata = dict(doc.metadata)
            metadata["start_index"] = window.start_index
            chunks.append(Chunk(page_content=window.text, metadata=metadata))
    # Step 3: section tags on those chunks.
    page_texts = {
        doc.metadata["page"]: doc.page_content
        for doc in page_docs
        if isinstance(doc.metadata.get("page"), int)
    }
    annotate_chunk_sections(chunks, page_texts)
    return chunks
