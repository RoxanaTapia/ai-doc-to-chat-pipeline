"""Stage 1 search: meaning search, word search, RRF merge, find_candidates."""

from __future__ import annotations

from collections import defaultdict

from langchain_core.documents import Document

from ai_doc.rag.config import RetrievalConfig
from ai_doc.rag.index import tokenize_for_bm25
from ai_doc.rag.question import prefer_clause_chunks

from .indexes import FirstStageResult, SearchIndexes
from .scores import distance_to_ui_similarity, doc_key, normalize_scores


def meaning_search(
    query: str,
    *,
    vector_store,
    fetch_k: int,
) -> list[tuple[Document, float]]:
    """Meaning search: ask the embedding index for the top dense hits."""
    return vector_store.similarity_search_with_score(query, k=fetch_k)


def select_early_or_global(
    dense_results: list[tuple[Document, float]],
    *,
    config: RetrievalConfig,
    limit: int,
) -> tuple[list[tuple[Document, float]], str, dict[str, int]]:
    """Prefer early pages; fall back to the full dense list when none qualify.

    Story: early pages are usually the contract body. When none match, keep the
    global ranking so the ask still has something to cite.
    Steps: filter by early_page_max, then take limit, then convert distance to
    a UI similarity score.
    Downstream: hybrid fallbacks reuse this so dense is searched once.
    """
    early_page_results: list[tuple[Document, float]] = []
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


def word_search(
    question: str,
    *,
    chunks: list[Document],
    bm25_index,
    fetch_k: int,
) -> list[Document]:
    """Word search: rank chunks by BM25 and return the top sparse hits."""
    query_tokens = tokenize_for_bm25(question)
    return sparse_candidates(
        query_tokens,
        chunks=chunks,
        bm25_index=bm25_index,
        fetch_k=fetch_k,
    )


def sparse_candidates(
    query_tokens: list[str],
    *,
    chunks: list[Document],
    bm25_index,
    fetch_k: int,
) -> list[Document]:
    """Rank chunks by BM25 from already-tokenized query words."""
    bm25_scores = bm25_index.get_scores(query_tokens)
    top_sparse_indices = [
        idx
        for idx, _score in sorted(
            enumerate(bm25_scores),
            key=lambda item: item[1],
            reverse=True,
        )[:fetch_k]
    ]
    return [chunks[idx] for idx in top_sparse_indices]


def merge_with_rrf(
    dense_results: list[tuple[Document, float]],
    sparse_docs: list[Document],
    *,
    config: RetrievalConfig,
    limit: int,
) -> tuple[list[tuple[Document, float]], dict[str, int]]:
    """Merge meaning and word ranks with Reciprocal Rank Fusion."""
    fused_scores: dict[tuple[str | int, str | int, str], float] = defaultdict(float)
    doc_map: dict[tuple[str | int, str | int, str], Document] = {}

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


def can_word_search(*, bm25_index, query_tokens: list[str]) -> bool:
    """True when BM25 and query tokens are both usable for a word search."""
    return bm25_index is not None and bool(query_tokens)


def meaning_only(
    dense_results: list[tuple[Document, float]],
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
    dense_results: list[tuple[Document, float]],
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
    chunks: list[Document],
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
        reason = "bm25_unavailable" if bm25_index is None else "empty_query_tokens"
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
    return FirstStageResult(ranked=ranked, mode="hybrid_rrf", warning=None, diag=diag)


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
    if strategy == "hybrid":
        result = hybrid_search(
            question,
            vector_store=indexes.faiss,
            chunks=indexes.chunks,
            bm25_index=indexes.bm25,
            config=config,
            limit=limit,
        )
        warning = result.warning or indexes.bm25_warning
        ranked = prefer_clause_chunks(question, result.ranked, indexes.chunks)
        return FirstStageResult(
            ranked=ranked,
            mode=result.mode,
            warning=warning,
            diag=result.diag,
        )

    result = semantic_search(question, vector_store=indexes.faiss, config=config, limit=limit)
    ranked = prefer_clause_chunks(question, result.ranked, indexes.chunks)
    return FirstStageResult(
        ranked=ranked,
        mode=result.mode,
        warning=None,
        diag=result.diag,
    )
