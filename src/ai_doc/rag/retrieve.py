"""Retrieve step: find the best pages with FAISS and BM25, then rerank when it is on."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass

from langchain_core.documents import Document

from ai_doc.rag.chunk import limit_chunks_per_page
from ai_doc.rag.citations import dedupe_similar_chunks
from ai_doc.rag.config import RetrievalConfig
from ai_doc.rag.index import tokenize_for_bm25
from ai_doc.rag.question import apply_section_aware_retrieval, prefer_clause_chunks

__all__ = [
    "FinalizeResult",
    "FirstStageResult",
    "RerankResult",
    "RetrievalConfig",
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
    "select_early_or_global",
    "semantic_search",
    "sparse_candidates",
    "word_search",
]


@dataclass(frozen=True)
class FirstStageResult:
    """Dense or hybrid candidates before rerank and section routing."""

    ranked: list[tuple[Document, float]]
    mode: str
    warning: str | None
    diag: Mapping[str, int]

    def __iter__(self) -> Iterator[object]:
        yield self.ranked
        yield self.mode
        yield self.warning
        yield self.diag


@dataclass(frozen=True)
class FinalizeResult:
    """Top-k pages after rerank, section boost, page cap, and dedupe."""

    ranked: list[tuple[Document, float]]
    mode: str
    warning: str | None

    def __iter__(self) -> Iterator[object]:
        yield self.ranked
        yield self.mode
        yield self.warning


@dataclass(frozen=True)
class RerankResult:
    """Pool after the optional cross-encoder pass, before keep-top-k."""

    ranked: list[tuple[Document, float]]
    mode: str
    warning: str | None


@dataclass(frozen=True)
class SearchIndexes:
    """FAISS, BM25, and the chunk list the first stage searches."""

    faiss: object
    bm25: object | None
    bm25_warning: str | None
    chunks: list[Document]


def doc_key(doc: Document) -> tuple:
    """Stable key for merging dense and sparse retrieval results."""
    stable_fingerprint = hashlib.blake2b(
        doc.page_content[:300].encode("utf-8", errors="ignore"),
        digest_size=12,
    ).hexdigest()
    return (
        doc.metadata.get("page", "N/A"),
        doc.metadata.get("start_index", "N/A"),
        stable_fingerprint,
    )


def distance_to_ui_similarity(distance: float) -> float:
    return 1.0 / (1.0 + max(distance, 0.0))


def normalize_scores(scores: list[float]) -> list[float]:
    if not scores:
        return []
    if len(scores) == 1:
        return [1.0]
    minimum = min(scores)
    maximum = max(scores)
    if maximum - minimum <= 1e-12:
        return [1.0 for _ in scores]
    return [(score - minimum) / (maximum - minimum) for score in scores]


def meaning_search(
    query: str,
    *,
    vector_store,
    fetch_k: int,
) -> list[tuple[Document, float]]:
    """Meaning search: ask the embedding index for the top dense hits."""
    return vector_store.similarity_search_with_score(query, k=fetch_k)


dense_candidates = meaning_search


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
    fused_scores: dict[tuple, float] = defaultdict(float)
    doc_map: dict[tuple, Document] = {}

    for rank, (doc, _distance) in enumerate(dense_results, start=1):
        key = doc_key(doc)
        doc_map[key] = doc
        fused_scores[key] += config.dense_weight / (config.rrf_k + rank)

    for rank, doc in enumerate(sparse_docs, start=1):
        key = doc_key(doc)
        doc_map[key] = doc
        fused_scores[key] += config.bm25_weight / (config.rrf_k + rank)

    ranked_keys = sorted(fused_scores, key=fused_scores.get, reverse=True)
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


fuse_rrf = merge_with_rrf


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


hybrid_rrf_search = hybrid_search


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


# Old public name; scripts and older call sites may still import it.
first_stage_retrieval = find_candidates


def apply_reranker(
    query: str,
    candidates: list[tuple[Document, float]],
    *,
    top_n: int,
    top_k: int,
    predict: Callable,
) -> tuple[list[tuple[Document, float]], str | None]:
    """Second-stage reranking. ``predict`` scores (query, passage) pairs."""
    if not candidates:
        return [], None
    try:
        effective_top_n = max(1, int(top_n))
        limited_candidates = candidates[:effective_top_n]
        pairs = [(query, doc.page_content[:2000]) for doc, _score in limited_candidates]
        raw_scores = predict(pairs)
        if hasattr(raw_scores, "tolist"):
            score_values = [float(score) for score in raw_scores.tolist()]
        else:
            score_values = [float(score) for score in raw_scores]
        normalized = normalize_scores(score_values)
        reranked = [
            (doc, normalized_score)
            for (doc, _original_score), normalized_score in zip(limited_candidates, normalized)
        ]
        reranked.sort(key=lambda item: item[1], reverse=True)

        final_results = reranked[:top_k]
        if len(final_results) < top_k:
            seen_keys = {doc_key(doc) for doc, _score in final_results}
            for doc, score in candidates:
                key = doc_key(doc)
                if key in seen_keys:
                    continue
                final_results.append((doc, score))
                seen_keys.add(key)
                if len(final_results) >= top_k:
                    break
        return final_results, None
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        return candidates[:top_k], (
            f"Reranker unavailable ({exc}). Falling back to first-stage ranking."
        )


def rerank(
    query: str,
    *,
    candidate_pool: list[tuple[Document, float]],
    mode: str,
    enable_reranker: bool,
    rerank_predict: Callable | None,
    config: RetrievalConfig,
) -> RerankResult:
    """Rerank: the cross-encoder re-sorts candidates when it is on.

    Stage 2 of 2: the cross-encoder re-sorts stage 1 candidates.
    Story: first-stage order is a draft; the cross-encoder reshapes it.
    Steps: optional predict, then tag the mode with ``_reranked``.
    Downstream: ``keep_top_k`` cuts and diversifies this pool.
    """
    pool = candidate_pool
    reranker_warning: str | None = None
    # --- Phase A: optional cross-encoder rerank ---
    if enable_reranker and rerank_predict is not None:
        pool, reranker_warning = apply_reranker(
            query,
            candidate_pool,
            top_n=config.reranker_top_n,
            top_k=config.top_k,
            predict=rerank_predict,
        )
        mode = f"{mode}_reranked"
    return RerankResult(ranked=pool, mode=mode, warning=reranker_warning)


def keep_top_k(
    query: str,
    *,
    pool: list[tuple[Document, float]],
    mode: str,
    reranker_warning: str | None,
    config: RetrievalConfig,
) -> FinalizeResult:
    """Keep top k: section-aware boost or plain cut, page cap, then dedupe.

    Story: after rerank, trim and diversify so the model sees a tight context.
    Steps: section-aware or plain truncate, page cap, near-duplicate drop.
    Downstream: hard section filter and context assembly use this top-k.
    """
    # --- Phase B: section routing or plain top-k cut ---
    section_warning: str | None = None
    if config.section_aware_enabled:
        pool, section_warning = apply_section_aware_retrieval(
            query,
            pool,
            top_k=config.top_k,
            boost=config.section_aware_boost,
            min_matching=config.section_aware_min_chunks,
        )
        if section_warning:
            mode = f"{mode}_section_aware"
    else:
        pool = pool[: config.top_k]

    # --- Phase C: page diversity ---
    if config.max_chunks_per_page > 0:
        pool = limit_chunks_per_page(
            pool, top_k=config.top_k, max_per_page=config.max_chunks_per_page
        )

    # --- Phase D: near-duplicate drop ---
    if config.dedupe_similar_chunks:
        pool = dedupe_similar_chunks(
            pool,
            top_k=config.top_k,
            prefix_chars=config.dedupe_prefix_chars,
        )
        mode = f"{mode}_deduped"

    combined_warning = (
        " · ".join(part for part in (reranker_warning, section_warning) if part) or None
    )
    return FinalizeResult(
        ranked=pool[: config.top_k],
        mode=mode,
        warning=combined_warning,
    )


def finalize_retrieval(
    query: str,
    *,
    candidate_pool: list[tuple[Document, float]],
    mode: str,
    enable_reranker: bool,
    rerank_predict: Callable | None,
    config: RetrievalConfig,
) -> FinalizeResult:
    """Rerank, then keep top k. Thin wrapper; result matches the old one-shot path."""
    reranked = rerank(
        query,
        candidate_pool=candidate_pool,
        mode=mode,
        enable_reranker=enable_reranker,
        rerank_predict=rerank_predict,
        config=config,
    )
    return keep_top_k(
        query,
        pool=reranked.ranked,
        mode=reranked.mode,
        reranker_warning=reranked.warning,
        config=config,
    )
