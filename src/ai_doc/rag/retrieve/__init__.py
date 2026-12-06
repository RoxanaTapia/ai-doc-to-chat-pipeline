"""Retrieve: stage 1 search, stage 2 rerank, then keep top k.

Front door for the retrieve package. Callers import from ``ai_doc.rag.retrieve``.
"""

from __future__ import annotations

from ai_doc.rag.config import RetrievalConfig

from .indexes import FinalizeResult, FirstStageResult, RerankResult, SearchIndexes
from .pipeline import Retrieval, RetrievalFailed, RetrieveOptions, retrieve
from .rerank import apply_reranker, rerank
from .scores import distance_to_ui_similarity, doc_key, normalize_scores
from .search import (
    can_word_search,
    find_candidates,
    hybrid_search,
    meaning_only,
    meaning_search,
    merge_with_rrf,
    select_early_or_global,
    semantic_search,
    sparse_candidates,
    word_search,
)
from .top_k import finalize_retrieval, keep_top_k

__all__ = [
    "FinalizeResult",
    "FirstStageResult",
    "RerankResult",
    "Retrieval",
    "RetrievalConfig",
    "RetrievalFailed",
    "RetrieveOptions",
    "SearchIndexes",
    "apply_reranker",
    "can_word_search",
    "dense_candidates",
    "distance_to_ui_similarity",
    "doc_key",
    "finalize_retrieval",
    "find_candidates",
    "first_stage_retrieval",
    "fuse_rrf",
    "hybrid_rrf_search",
    "hybrid_search",
    "keep_top_k",
    "meaning_only",
    "meaning_search",
    "merge_with_rrf",
    "normalize_scores",
    "rerank",
    "retrieve",
    "select_early_or_global",
    "semantic_search",
    "sparse_candidates",
    "word_search",
]

# ---------------------------------------------------------------------------
# Old aliases: stay for clients pinned to older tags.
# ---------------------------------------------------------------------------
dense_candidates = meaning_search
fuse_rrf = merge_with_rrf
hybrid_rrf_search = hybrid_search
first_stage_retrieval = find_candidates
