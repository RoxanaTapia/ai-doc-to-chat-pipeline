"""Split each page into header-bounded sections before windowing.

Story: a page with clause headers becomes one chunk per section, plus preamble and notes.
Steps: find headers, keep preamble, peel bleed, emit section chunks.
Downstream: chunk_pages windows these section documents.
"""

from __future__ import annotations

from ai_doc.rag.chunking.bleed import _peel_trailing_bleed
from ai_doc.rag.chunking.chunk import Chunk
from ai_doc.rag.chunking.headers import find_legal_headers


def split_documents_by_legal_headers(page_docs: list[Chunk]) -> list[Chunk]:
    """
    Split each page into header-bounded sections before character chunking (tuning #2).

    Keeps preamble (text before the first header) as its own document when non-empty.
    Peels trailing TOC/FAQ bleed from section bodies into a separate notes document.
    """
    section_docs: list[Chunk] = []
    for page_doc in page_docs:
        text = page_doc.page_content or ""
        base_metadata = dict(page_doc.metadata)
        headers = find_legal_headers(text)
        page_bleed: list[str] = []

        if not headers:
            section_docs.append(page_doc)
            continue

        if headers[0][0] > 0:
            preamble = text[: headers[0][0]].strip()
            if preamble:
                section_docs.append(
                    Chunk(
                        page_content=preamble,
                        metadata={**base_metadata, "section_title": "preamble"},
                    )
                )

        for index, (pos, section_id, title) in enumerate(headers):
            end = headers[index + 1][0] if index + 1 < len(headers) else len(text)
            section_text = text[pos:end].strip()
            if not section_text:
                continue
            body, bleed = _peel_trailing_bleed(section_text)
            if bleed:
                page_bleed.append(bleed)
            if not body:
                continue
            section_docs.append(
                Chunk(
                    page_content=body,
                    metadata={
                        **base_metadata,
                        "section": section_id,
                        "section_title": title,
                    },
                )
            )

        if page_bleed:
            notes = "\n\n".join(page_bleed).strip()
            if notes:
                section_docs.append(
                    Chunk(
                        page_content=notes,
                        metadata={**base_metadata, "section_title": "notes"},
                    )
                )

    return section_docs if section_docs else page_docs
