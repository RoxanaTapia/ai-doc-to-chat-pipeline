"""Stage 1 search: meaning search, word search, RRF merge, find_candidates.

Story: FAISS finds chunks close in meaning; BM25 finds chunks that share words; RRF merges them.
Steps: hybrid or semantic search, then prefer_clause_chunks.
Downstream: rerank and keep top k reshape this pool.

Meaning search lives in meaning.py. Word search lives in words.py. Rank fusion lives in rrf.py.
"""

from __future__ import annotations

from ai_doc.chunking.chunk import Chunk
from ai_doc.index.bm25 import tokenize_for_bm25
from ai_doc.retrieval_settings import RetrievalConfig
from ai_doc.retrieve.clauses import prefer_clause_chunks

from .indexes import FirstStageResult, SearchIndexes
from .meaning import meaning_search, select_early_or_global, semantic_search
from .results import HYBRID_STRATEGY
from .rrf import merge_with_rrf
from .scores import distance_to_ui_similarity, doc_key, normalize_scores
from .words import can_word_search, sparse_candidates, word_search

HYBRID_RRF_MODE = "hybrid_rrf"
_BM25_UNAVAILABLE = "bm25_unavailable"
_EMPTY_QUERY_TOKENS = "empty_query_tokens"

__all__ = [
    "can_word_search",
    "find_candidates",
    "hybrid_search",
    "meaning_only",
    "meaning_search",
    "merge_with_rrf",
    "select_early_or_global",
    "semantic_search",
    "sparse_candidates",
    "word_search",
    "_semantic_fallback_from_dense",
    "Chunk",
    "FirstStageResult",
    "RetrievalConfig",
    "SearchIndexes",
    "distance_to_ui_similarity",
    "doc_key",
    "normalize_scores",
    "prefer_clause_chunks",
    "tokenize_for_bm25",
]


def meaning_only(
    dense_results: list[tuple[Chunk, float]],
    *,
    config: RetrievalConfig,
    limit: int,
    reason: str,
) -> FirstStageResult:
    """Fall back to meaning search alone when word search cannot run."""
    return _semantic_fallback_from_dense(
        dense_results,
        config=config,
        limit=limit,
        mode_suffix=reason,
    )


def _semantic_fallback_from_dense(
    dense_results: list[tuple[Chunk, float]],
    *,
    config: RetrievalConfig,
    limit: int,
    mode_suffix: str,
) -> FirstStageResult:
    """Reuse one dense pass when hybrid cannot run BM25."""
    ranked, semantic_mode, semantic_diag = select_early_or_global(
        dense_results, config=config, limit=limit
    )
    return FirstStageResult(
        ranked=ranked,
        mode=f"{semantic_mode}_{mode_suffix}",
        warning=None,
        diag={
            **semantic_diag,
            "sparse_candidates": 0,
            "fused_candidates": len(ranked),
        },
    )


def hybrid_search(
    question: str,
    *,
    vector_store,
    chunks: list[Chunk],
    bm25_index,
    config: RetrievalConfig,
    limit: int | None = None,
) -> FirstStageResult:
    """Hybrid retrieval: meaning search, word search, then merge with RRF.

    Story: one meaning pass always runs. Word search joins when BM25 and query
    tokens are usable; otherwise the same dense hits drive the meaning-only
    fallback.
    Steps: 1 meaning search, 2 word search or meaning-only, 3 merge with RRF.
    Downstream: find_candidates may lift a preferred clause next.
    """
    effective_limit = max(1, int(limit or config.top_k))
    # Step 1: meaning search (embeddings). Fallbacks reuse these hits.
    dense_results = meaning_search(question, vector_store=vector_store, fetch_k=config.fetch_k)

    query_tokens = tokenize_for_bm25(question)
    if not can_word_search(bm25_index=bm25_index, query_tokens=query_tokens):
        reason = _BM25_UNAVAILABLE if bm25_index is None else _EMPTY_QUERY_TOKENS
        return meaning_only(
            dense_results,
            config=config,
            limit=effective_limit,
            reason=reason,
        )

    # Step 2: word search (BM25).
    sparse_docs = word_search(
        question,
        chunks=chunks,
        bm25_index=bm25_index,
        fetch_k=config.bm25_fetch_k,
    )
    # Step 3: merge ranks with RRF.
    ranked, diag = merge_with_rrf(
        dense_results,
        sparse_docs,
        config=config,
        limit=effective_limit,
    )
    return FirstStageResult(ranked=ranked, mode=HYBRID_RRF_MODE, warning=None, diag=diag)


def find_candidates(
    question: str,
    *,
    strategy: str,
    indexes: SearchIndexes,
    config: RetrievalConfig,
    limit: int,
) -> FirstStageResult:
    """Find the candidate pool that ``rerank`` (stage 2) sorts next.

    Stage 1 of 2 (hybrid RRF search); stage 2 is rerank.
    Story: FAISS finds chunks close in meaning; BM25 finds chunks that share
    the question's words; RRF merges the two rankings when the strategy is
    hybrid. Semantic strategy runs FAISS only. A preferred clause may rise next.
    Steps: hybrid or semantic search, then prefer_clause_chunks.
    Downstream: demo rerank and keep top k reshape this pool.
    """
    # Step 1: hybrid or semantic search.
    if strategy == HYBRID_STRATEGY:
        result = hybrid_search(
            question,
            vector_store=indexes.faiss,
            chunks=indexes.chunks,
            bm25_index=indexes.bm25,
            config=config,
            limit=limit,
        )
        warning = result.warning or indexes.bm25_warning
        # Step 2: lift a preferred clause.
        ranked = prefer_clause_chunks(question, result.ranked, indexes.chunks)
        return FirstStageResult(
            ranked=ranked,
            mode=result.mode,
            warning=warning,
            diag=result.diag,
        )

    result = semantic_search(question, vector_store=indexes.faiss, config=config, limit=limit)
    # Step 2: lift a preferred clause.
    ranked = prefer_clause_chunks(question, result.ranked, indexes.chunks)
    return FirstStageResult(
        ranked=ranked,
        mode=result.mode,
        warning=None,
        diag=result.diag,
    )
