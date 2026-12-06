"""Stage 2 rerank: optional cross-encoder re-sort of stage 1 candidates."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.documents import Document

from ai_doc.rag.config import RetrievalConfig

from .indexes import RerankResult
from .scores import doc_key, normalize_scores

# Maximum passage length sent to the cross-encoder reranker.
_RERANKER_MAX_PASSAGE_CHARS = 2000


def apply_reranker(
    query: str,
    candidates: list[tuple[Document, float]],
    *,
    top_n: int,
    top_k: int,
    predict: Callable[[list[tuple[str, str]]], Any],
) -> tuple[list[tuple[Document, float]], str | None]:
    """Second-stage reranking. ``predict`` scores (query, passage) pairs."""
    if not candidates:
        return [], None
    try:
        effective_top_n = max(1, int(top_n))
        limited_candidates = candidates[:effective_top_n]
        pairs = [
            (query, doc.page_content[:_RERANKER_MAX_PASSAGE_CHARS])
            for doc, _score in limited_candidates
        ]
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
    rerank_predict: Callable[[list[tuple[str, str]]], Any] | None,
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
