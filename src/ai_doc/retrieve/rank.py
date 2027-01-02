"""Rank: optional rerank, then keep top k.

Story: first-stage order is a draft; the cross-encoder may reshape it; then the pool is trimmed.
Steps: optional predict, keep top k, then tag each chunk's similarity score.
Downstream: narrow_to_section keeps the asked clause.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from ai_doc.chunking.chunk import Chunk
from ai_doc.chunking.page_cap import limit_chunks_per_page
from ai_doc.retrieve.find import normalize_scores
from ai_doc.retrieve.narrow import (
    chunk_content_matches_section,
    extract_target_section,
    section_chunk_key,
)
from ai_doc.retrieve.results import FinalizeResult, FirstStageResult, RankedPool, RerankResult
from ai_doc.retrieve.settings import RankSettings

# Maximum passage length sent to the cross-encoder reranker.
_RERANKER_MAX_PASSAGE_CHARS = 2000
# Snippets longer than this may count as near-duplicates of a containing snippet.
_NEAR_DUPLICATE_MIN_CHARS = 40
# Default prefix used when the caller does not pass a config value.
_DEFAULT_DEDUPE_PREFIX_CHARS = 180
# A short chunk on a page that also has a much longer chunk is treated as boilerplate.
_TINY_CHUNK_RATIO = 2


def _apply_reranker(
    query: str,
    candidates: list[tuple[Chunk, float]],
    *,
    top_n: int,
    top_k: int,
    predict: Callable[[list[tuple[str, str]]], Any],
) -> tuple[list[tuple[Chunk, float]], str | None]:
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
            seen_keys = {doc.key for doc, _score in final_results}
            for doc, score in candidates:
                key = doc.key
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


def _section_matches(doc: Chunk, target: str) -> bool:
    """Metadata or content confirms the chunk belongs to the target section."""
    if chunk_content_matches_section(doc.page_content, target):
        return True
    return str(doc.metadata.get("section") or "") == target


def _apply_section_aware_retrieval(
    query: str,
    candidates: list[tuple[Chunk, float]],
    *,
    top_k: int,
    boost: float = 1.5,
    min_matching: int = 2,
) -> tuple[list[tuple[Chunk, float]], str | None]:
    """Prefer chunks from the named section when the question asks for one."""
    target = extract_target_section(query)
    if not target or not candidates:
        return candidates[:top_k], None

    boosted: list[tuple[Chunk, float]] = []
    for doc, score in candidates:
        if _section_matches(doc, target):
            boosted.append((doc, score * boost))
        else:
            boosted.append((doc, score))
    boosted.sort(key=lambda item: item[1], reverse=True)

    matching = [item for item in boosted if _section_matches(item[0], target)]
    unknown = [
        item
        for item in boosted
        if not item[0].metadata.get("section")
        and not chunk_content_matches_section(item[0].page_content, target)
    ]
    off_section = [item for item in boosted if item not in matching and item not in unknown]

    if len(matching) >= min_matching:
        pool = matching + unknown
    elif matching:
        pool = matching + unknown + off_section
    else:
        pool = boosted

    final: list[tuple[Chunk, float]] = []
    seen: set[tuple] = set()
    for doc, score in pool:
        key = section_chunk_key(doc)
        if key in seen:
            continue
        seen.add(key)
        final.append((doc, score))
        if len(final) >= top_k:
            break

    in_top = sum(1 for doc, _score in final if _section_matches(doc, target))
    warning = None
    if in_top < min_matching:
        warning = (
            f"Section {target}: only {in_top} tagged chunk(s) in top-{top_k}; "
            "showing best-effort matches."
        )
    return final[:top_k], warning


def _normalize_snippet(text: str, prefix_chars: int) -> str:
    return " ".join((text or "").split())[:prefix_chars].lower()


def _is_near_duplicate(snippet: str, seen: list[str]) -> bool:
    if not snippet:
        return True
    for prev in seen:
        if snippet == prev:
            return True
        if (
            len(snippet) > _NEAR_DUPLICATE_MIN_CHARS
            and len(prev) > _NEAR_DUPLICATE_MIN_CHARS
            and (snippet in prev or prev in snippet)
        ):
            return True
    return False


def _dedupe_similar_chunks(
    candidates: list[tuple[Chunk, float]],
    *,
    top_k: int,
    prefix_chars: int = _DEFAULT_DEDUPE_PREFIX_CHARS,
    min_tiny_chars: int = _NEAR_DUPLICATE_MIN_CHARS,
) -> list[tuple[Chunk, float]]:
    """Drop near-duplicate chunks (same page, overlapping prefix, or tiny boilerplate)."""
    if not candidates:
        return []

    page_max_lens: dict[object, int] = {}
    for doc, _score in candidates:
        page = doc.metadata.get("page")
        length = len((doc.page_content or "").strip())
        page_max_lens[page] = max(page_max_lens.get(page, 0), length)

    final: list[tuple[Chunk, float]] = []
    seen_snippets: list[str] = []

    for doc, score in candidates:
        text = (doc.page_content or "").strip()
        snippet = _normalize_snippet(text, prefix_chars)
        if _is_near_duplicate(snippet, seen_snippets):
            continue

        page = doc.metadata.get("page")
        too_short = len(text) < min_tiny_chars
        longer_on_page = page_max_lens.get(page, 0) > len(text) * _TINY_CHUNK_RATIO
        if too_short and longer_on_page:
            continue

        seen_snippets.append(snippet)
        final.append((doc, score))
        if len(final) >= top_k:
            break

    return final


def _rerank(
    query: str,
    *,
    candidate_pool: list[tuple[Chunk, float]],
    mode: str,
    enable_reranker: bool,
    rerank_predict: Callable[[list[tuple[str, str]]], Any] | None,
    settings: RankSettings,
) -> RerankResult:
    """Rerank: the cross-encoder re-sorts candidates when it is on.

    Stage 2 of 2: the cross-encoder re-sorts stage 1 candidates.
    Story: first-stage order is a draft; the cross-encoder reshapes it.
    Steps: optional predict, then tag the mode with ``_reranked``.
    Downstream: keep top k cuts and diversifies this pool.
    """
    pool = candidate_pool
    reranker_warning: str | None = None
    # Step 1: optional cross-encoder rerank.
    if enable_reranker and rerank_predict is not None:
        pool, reranker_warning = _apply_reranker(
            query,
            candidate_pool,
            top_n=settings.reranker.top_n,
            top_k=settings.top_k,
            predict=rerank_predict,
        )
        mode = f"{mode}_reranked"
    return RerankResult(ranked=pool, mode=mode, warning=reranker_warning)


def _keep_top_k(
    query: str,
    *,
    pool: list[tuple[Chunk, float]],
    mode: str,
    reranker_warning: str | None,
    settings: RankSettings,
) -> FinalizeResult:
    """Keep top k: section-aware boost or plain cut, page cap, then dedupe.

    Story: after rerank, trim and diversify so the model sees a tight context.
    Steps: section-aware or plain truncate, page cap, near-duplicate drop.
    Downstream: hard section filter and context assembly use this top-k.
    """
    # Step 1: section routing or plain top-k cut.
    section_warning: str | None = None
    if settings.section_boost.enabled:
        pool, section_warning = _apply_section_aware_retrieval(
            query,
            pool,
            top_k=settings.top_k,
            boost=settings.section_boost.boost,
            min_matching=settings.section_boost.min_chunks,
        )
        if section_warning:
            mode = f"{mode}_section_aware"
    else:
        pool = pool[: settings.top_k]

    # Step 2: page diversity.
    if settings.max_chunks_per_page > 0:
        pool = limit_chunks_per_page(
            pool, top_k=settings.top_k, max_per_page=settings.max_chunks_per_page
        )

    # Step 3: near-duplicate drop.
    if settings.dedupe.enabled:
        pool = _dedupe_similar_chunks(
            pool,
            top_k=settings.top_k,
            prefix_chars=settings.dedupe.prefix_chars,
        )
        mode = f"{mode}_deduped"

    combined_warning = (
        " · ".join(part for part in (reranker_warning, section_warning) if part) or None
    )
    return FinalizeResult(
        ranked=pool[: settings.top_k],
        mode=mode,
        warning=combined_warning,
    )


def rank(
    question: str,
    candidates: FirstStageResult,
    *,
    reranker: Callable[..., object] | None,
    settings: RankSettings,
) -> RankedPool:
    """Rerank when given, keep top k, and tag each chunk's similarity score.

    Story: a reranker may reshape first-stage order; then the pool is trimmed to top k.
    Steps: rerank, keep top k, then tag each chunk's similarity score.
    Downstream: narrow_to_section keeps the asked clause.
    """
    enable_reranker = reranker is not None
    timer_start = time.perf_counter() if enable_reranker else None
    # Step 1: optional cross-encoder rerank.
    reranked = _rerank(
        question,
        candidate_pool=candidates.ranked,
        mode=candidates.mode,
        enable_reranker=enable_reranker,
        rerank_predict=reranker,
        settings=settings,
    )
    # Step 2: keep top k.
    top = _keep_top_k(
        question,
        pool=reranked.ranked,
        mode=reranked.mode,
        reranker_warning=reranked.warning,
        settings=settings,
    )
    rerank_ms = (time.perf_counter() - timer_start) * 1000.0 if timer_start is not None else 0.0
    chunks = top.ranked
    # Step 3: tag each chunk's similarity score.
    for doc, score in chunks:
        # Chunk is frozen. The metadata dict is not, so the score is written in place.
        doc.metadata["similarity"] = score
    return RankedPool(chunks=chunks, mode=top.mode, warning=top.warning, rerank_ms=rerank_ms)
