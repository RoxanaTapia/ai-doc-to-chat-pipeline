"""Retrieve: stage 1 search, stage 2 rerank, then keep top k.

Front door for the retrieve package. Callers import from ``ai_doc.retrieve``.
"""

from __future__ import annotations

from ai_doc.retrieval_settings import RetrievalConfig

from .from_settings import query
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
from .top_k import keep_top_k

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
    "distance_to_ui_similarity",
    "doc_key",
    "find_candidates",
    "hybrid_search",
    "keep_top_k",
    "meaning_only",
    "meaning_search",
    "merge_with_rrf",
    "normalize_scores",
    "query",
    "rerank",
    "retrieve",
    "select_early_or_global",
    "semantic_search",
    "sparse_candidates",
    "word_search",
]

# ---------------------------------------------------------------------------
# Backward-compatible aliases for older imports.
# ---------------------------------------------------------------------------
dense_candidates = meaning_search
first_stage_retrieval = find_candidates
fuse_rrf = merge_with_rrf
hybrid_rrf_search = hybrid_search
