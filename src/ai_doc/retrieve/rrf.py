"""Merge meaning ranks and word ranks with Reciprocal Rank Fusion.

Story: a chunk that ranks well in either list should stay in the pool.
Steps: add weighted reciprocal ranks, sort, then normalize the kept scores.
Downstream: find_candidates may lift a preferred clause after this merge.
"""

from __future__ import annotations

from collections import defaultdict

from ai_doc.chunking.chunk import Chunk
from ai_doc.retrieval_settings import RetrievalConfig

from .scores import doc_key, normalize_scores


def merge_with_rrf(
    dense_results: list[tuple[Chunk, float]],
    sparse_docs: list[Chunk],
    *,
    config: RetrievalConfig,
    limit: int,
) -> tuple[list[tuple[Chunk, float]], dict[str, int]]:
    """Merge meaning and word ranks with Reciprocal Rank Fusion."""
    fused_scores: dict[tuple[str | int, str | int, str], float] = defaultdict(float)
    doc_map: dict[tuple[str | int, str | int, str], Chunk] = {}

    for rank, (doc, _distance) in enumerate(dense_results, start=1):
        key = doc_key(doc)
        doc_map[key] = doc
        fused_scores[key] += config.dense_weight / (config.rrf_k + rank)

    for rank, doc in enumerate(sparse_docs, start=1):
        key = doc_key(doc)
        doc_map[key] = doc
        fused_scores[key] += config.bm25_weight / (config.rrf_k + rank)

    ranked_keys = sorted(fused_scores, key=lambda key: fused_scores[key], reverse=True)
    top_candidates = [(doc_map[key], fused_scores[key]) for key in ranked_keys[:limit]]
    normalized_scores = normalize_scores([score for _doc, score in top_candidates])
    normalized_candidates = [
        (doc, normalized_score)
        for (doc, _original_score), normalized_score in zip(top_candidates, normalized_scores)
    ]
    diag = {
        "dense_candidates": len(dense_results),
        "sparse_candidates": len(sparse_docs),
        "fused_candidates": len(ranked_keys),
        "selected_before_rerank": len(top_candidates),
        "used_global_fallback": False,
    }
    return normalized_candidates[:limit], diag
