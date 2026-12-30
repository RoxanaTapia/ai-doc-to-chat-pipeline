"""Meaning search against the FAISS index, with an early-page preference.

Story: early pages are usually the contract body. When none match, keep the global ranking.
Steps: search by meaning, keep early pages when any qualify, then convert distance to a UI score.
Downstream: hybrid search and the meaning-only fallback reuse these hits.
"""

from __future__ import annotations

from ai_doc.chunking.chunk import Chunk
from ai_doc.retrieval_settings import RetrievalConfig

from .indexes import FirstStageResult
from .scores import distance_to_ui_similarity


def meaning_search(
    query: str,
    *,
    vector_store,
    fetch_k: int,
) -> list[tuple[Chunk, float]]:
    """Meaning search: ask the embedding index for the top dense hits."""
    return vector_store.similarity_search_with_score(query, k=fetch_k)


def select_early_or_global(
    dense_results: list[tuple[Chunk, float]],
    *,
    config: RetrievalConfig,
    limit: int,
) -> tuple[list[tuple[Chunk, float]], str, dict[str, int]]:
    """Prefer early pages; fall back to the full dense list when none qualify.

    Story: early pages are usually the contract body. When none match, keep the
    global ranking so the ask still has something to cite.
    Steps: filter by early_page_max, then take limit, then convert distance to
    a UI similarity score.
    Downstream: hybrid fallbacks reuse this so dense is searched once.
    """
    early_page_results: list[tuple[Chunk, float]] = []
    for doc, score in dense_results:
        page = doc.metadata.get("page")
        if isinstance(page, int) and page <= config.early_page_max:
            early_page_results.append((doc, score))

    if early_page_results:
        selected = early_page_results[:limit]
        mode = "semantic_early_page"
    else:
        selected = dense_results[:limit]
        mode = "semantic_global_fallback"

    ranked = [(doc, distance_to_ui_similarity(float(distance))) for doc, distance in selected]
    diag = {
        "dense_candidates": len(dense_results),
        "early_page_candidates": len(early_page_results),
        "selected_before_rerank": len(selected),
        "used_global_fallback": mode == "semantic_global_fallback",
    }
    return ranked, mode, diag


def semantic_search(
    query: str,
    *,
    vector_store,
    config: RetrievalConfig,
    limit: int | None = None,
) -> FirstStageResult:
    """Dense retrieval with early-page preference."""
    effective_limit = max(1, int(limit or config.top_k))
    # Step 1: one meaning search, then early-or-global selection.
    dense_results = meaning_search(query, vector_store=vector_store, fetch_k=config.fetch_k)
    ranked, mode, diag = select_early_or_global(dense_results, config=config, limit=effective_limit)
    return FirstStageResult(ranked=ranked, mode=mode, warning=None, diag=diag)
