"""Split each page at its section headers, then into overlapping windows.

Story: each page or section becomes windows of chunk_size characters.
Steps: optional header split, then split_text, then section tags.
Downstream: index embeds these chunks.

Header scan lives in headers.py. Bleed peel lives in bleed.py.
Section split lives in header_split.py. Tags live in annotate.py.
The page cap lives in page_cap.py.
"""

from __future__ import annotations

from ai_doc.chunking.annotate import annotate_chunk_sections
from ai_doc.chunking.chunk import Chunk
from ai_doc.chunking.header_split import split_documents_by_legal_headers
from ai_doc.chunking.windows import split_text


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
