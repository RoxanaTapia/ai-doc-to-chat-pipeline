"""Build the context string from the kept chunks.

Story: the kept chunks become one context string the model reads.
Steps: assemble the context, then attach ranking and docs to the retrieval record.
Downstream: generate answers from ``Retrieval.context``.
"""

from __future__ import annotations

from dataclasses import replace

from ai_doc.chunking.chunk import Chunk
from ai_doc.retrieve.results import Ranked, RankedPool, Retrieval, RetrieveOptions

_UNKNOWN_PAGE = "?"


def _assemble_context(
    raw_results: list[tuple[Chunk, float]],
    *,
    use_page_separators: bool,
) -> str:
    """Build the exact context string that is fed to the generator."""
    if use_page_separators:
        chunks_with_pages = []
        for doc, _score in raw_results:
            page = doc.metadata.get("page", _UNKNOWN_PAGE)
            chunks_with_pages.append(f"─── Page {page} ───\nPage {page}: {doc.page_content}")
        return "\n".join(chunks_with_pages)
    return "\n\n".join(doc.page_content for doc, _score in raw_results)


def build_context(
    progress: Retrieval,
    ranked: RankedPool,
    section_chunks: Ranked,
    *,
    options: RetrieveOptions,
) -> Retrieval:
    """Attach the pre-filter ranking and the model context string.

    Story: the kept chunks become one context string the model reads.
    Steps: assemble the context, then attach ranking and docs to the retrieval record.
    Downstream: generate answers from ``context``; the demo shows ``raw_results``.
    """
    # Step 1: assemble the model context from the kept chunks.
    context = _assemble_context(section_chunks, use_page_separators=options.use_page_separators)
    # Step 2: attach the pre-filter ranking and the kept docs.
    return replace(
        progress,
        raw_results=ranked.chunks,
        retrieved_docs=[doc for doc, _score in section_chunks],
        context=context,
    )
