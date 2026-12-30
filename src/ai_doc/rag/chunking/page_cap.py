"""Cap how many chunks from the same page stay in the top-k list.

Story: one page should not fill the whole answer context.
Steps: walk the ranked list and skip a page after max_per_page hits.
Downstream: keep_top_k applies this after section-aware ranking.
"""

from __future__ import annotations

from ai_doc.rag.chunking.chunk import Chunk


def limit_chunks_per_page(
    candidates: list[tuple[Chunk, float]],
    *,
    top_k: int,
    max_per_page: int = 2,
) -> list[tuple[Chunk, float]]:
    """R4-D: cap how many chunks from the same page appear in top-k."""
    if max_per_page <= 0:
        return candidates[:top_k]

    page_counts: dict[object, int] = {}
    limited: list[tuple[Chunk, float]] = []
    for doc, score in candidates:
        page = doc.metadata.get("page", "?")
        if page_counts.get(page, 0) >= max_per_page:
            continue
        page_counts[page] = page_counts.get(page, 0) + 1
        limited.append((doc, score))
        if len(limited) >= top_k:
            break
    return limited
