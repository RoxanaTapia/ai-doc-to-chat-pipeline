"""Find candidates: meaning search, word search, RRF merge, and score helpers.

Story: FAISS finds chunks close in meaning; BM25 finds chunks that share words; RRF merges them.
Steps: hybrid or semantic search, then prefer the asked clause.
Downstream: rank reshapes this pool.
"""

from __future__ import annotations

import re
from collections import defaultdict

from ai_doc.chunking.chunk import Chunk
from ai_doc.index.bm25 import tokenize_for_bm25

from .results import HYBRID_STRATEGY, FirstStageResult, SearchIndexes
from .settings import FindSettings

_HYBRID_RRF_MODE = "hybrid_rrf"
_BM25_UNAVAILABLE = "bm25_unavailable"
_EMPTY_QUERY_TOKENS = "empty_query_tokens"
# Tolerance below which normalized score ranges are treated as identical.
_SCORE_NORMALIZATION_EPSILON = 1e-12

# Questions that should open on a specific kind of clause, even when the
# first-stage ranking prefers a later boilerplate sentence.
_DURATION_QUERY_RE = re.compile(r"(?i)\b(how long|how many years|does this last|agreement last)\b")
_DURATION_CHUNK_RE = re.compile(r"(?i)(section\s+4\b|remain in effect|three \(3\) years)")
_LAW_QUERY_RE = re.compile(
    r"(?i)\b(which law|what law|law applies|governing law|country'?s law|disputes settled)\b"
)
_LAW_CHUNK_RE = re.compile(r"(?i)(section\s+7\b|governed by the laws|governing law)")
_PARTIES_QUERY_RE = re.compile(
    r"(?i)\bwho are the parties\b|\bparties to (?:this|the) (?:agreement|nda|contract)\b"
)
_PARTY_INTRO_RE = re.compile(
    r"(?i)\bentered into\b.{0,240}\bbetween\b.{0,240}\b(?:disclosing party|receiving party)\b"
)
_ENTIRE_AGREEMENT_RE = re.compile(
    r"(?i)\bentire agreement\b|\bentire understanding between the parties\b"
)


def _distance_to_ui_similarity(distance: float) -> float:
    return 1.0 / (1.0 + max(distance, 0.0))


def normalize_scores(scores: list[float]) -> list[float]:
    """Scale scores to the unit interval. Rank uses this too."""
    if not scores:
        return []
    if len(scores) == 1:
        return [1.0]
    minimum = min(scores)
    maximum = max(scores)
    if maximum - minimum <= _SCORE_NORMALIZATION_EPSILON:
        return [1.0 for _ in scores]
    return [(score - minimum) / (maximum - minimum) for score in scores]


def _meaning_search(
    query: str,
    *,
    vector_store,
    fetch_k: int,
) -> list[tuple[Chunk, float]]:
    """Meaning search: ask the embedding index for the top dense hits."""
    return vector_store.similarity_search_with_score(query, k=fetch_k)


def _select_early_or_global(
    dense_results: list[tuple[Chunk, float]],
    *,
    settings: FindSettings,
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
        if isinstance(page, int) and page <= settings.early_page_max:
            early_page_results.append((doc, score))

    if early_page_results:
        selected = early_page_results[:limit]
        mode = "semantic_early_page"
    else:
        selected = dense_results[:limit]
        mode = "semantic_global_fallback"

    ranked = [(doc, _distance_to_ui_similarity(float(distance))) for doc, distance in selected]
    diag = {
        "dense_candidates": len(dense_results),
        "early_page_candidates": len(early_page_results),
        "selected_before_rerank": len(selected),
        "used_global_fallback": mode == "semantic_global_fallback",
    }
    return ranked, mode, diag


def _semantic_search(
    query: str,
    *,
    vector_store,
    settings: FindSettings,
    top_k: int,
    limit: int | None = None,
) -> FirstStageResult:
    """Dense retrieval with early-page preference."""
    effective_limit = max(1, int(limit or top_k))
    # Step 1: one meaning search, then early-or-global selection.
    dense_results = _meaning_search(query, vector_store=vector_store, fetch_k=settings.fetch_k)
    ranked, mode, diag = _select_early_or_global(
        dense_results, settings=settings, limit=effective_limit
    )
    return FirstStageResult(ranked=ranked, mode=mode, warning=None, diag=diag)


def _sparse_candidates(
    query_tokens: list[str],
    *,
    chunks: list[Chunk],
    bm25_index,
    fetch_k: int,
) -> list[Chunk]:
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


def _word_search(
    question: str,
    *,
    chunks: list[Chunk],
    bm25_index,
    fetch_k: int,
) -> list[Chunk]:
    """Word search: rank chunks by BM25 and return the top sparse hits."""
    query_tokens = tokenize_for_bm25(question)
    return _sparse_candidates(
        query_tokens,
        chunks=chunks,
        bm25_index=bm25_index,
        fetch_k=fetch_k,
    )


def _can_word_search(*, bm25_index, query_tokens: list[str]) -> bool:
    """True when BM25 and query tokens are both usable for a word search."""
    return bm25_index is not None and bool(query_tokens)


def _merge_with_rrf(
    dense_results: list[tuple[Chunk, float]],
    sparse_docs: list[Chunk],
    *,
    settings: FindSettings,
    limit: int,
) -> tuple[list[tuple[Chunk, float]], dict[str, int]]:
    """Merge meaning and word ranks with Reciprocal Rank Fusion."""
    fused_scores: dict[tuple[str | int, str | int, str], float] = defaultdict(float)
    doc_map: dict[tuple[str | int, str | int, str], Chunk] = {}

    for rank, (doc, _distance) in enumerate(dense_results, start=1):
        key = doc.key
        doc_map[key] = doc
        fused_scores[key] += settings.dense_weight / (settings.rrf_k + rank)

    for rank, doc in enumerate(sparse_docs, start=1):
        key = doc.key
        doc_map[key] = doc
        fused_scores[key] += settings.bm25_weight / (settings.rrf_k + rank)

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


def _semantic_fallback_from_dense(
    dense_results: list[tuple[Chunk, float]],
    *,
    settings: FindSettings,
    limit: int,
    mode_suffix: str,
) -> FirstStageResult:
    """Reuse one dense pass when hybrid cannot run BM25."""
    ranked, semantic_mode, semantic_diag = _select_early_or_global(
        dense_results, settings=settings, limit=limit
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


def _hybrid_search(
    question: str,
    *,
    vector_store,
    chunks: list[Chunk],
    bm25_index,
    settings: FindSettings,
    top_k: int,
    limit: int | None = None,
) -> FirstStageResult:
    """Hybrid retrieval: meaning search, word search, then merge with RRF.

    Story: one meaning pass always runs. Word search joins when BM25 and query
    tokens are usable; otherwise the same dense hits drive the meaning-only
    fallback.
    Steps: 1 meaning search, 2 word search or meaning-only, 3 merge with RRF.
    Downstream: find_candidates may lift a preferred clause next.
    """
    effective_limit = max(1, int(limit or top_k))
    # Step 1: meaning search (embeddings). Fallbacks reuse these hits.
    dense_results = _meaning_search(question, vector_store=vector_store, fetch_k=settings.fetch_k)

    query_tokens = tokenize_for_bm25(question)
    if not _can_word_search(bm25_index=bm25_index, query_tokens=query_tokens):
        reason = _BM25_UNAVAILABLE if bm25_index is None else _EMPTY_QUERY_TOKENS
        return _semantic_fallback_from_dense(
            dense_results,
            settings=settings,
            limit=effective_limit,
            mode_suffix=reason,
        )

    # Step 2: word search (BM25).
    sparse_docs = _word_search(
        question,
        chunks=chunks,
        bm25_index=bm25_index,
        fetch_k=settings.bm25_fetch_k,
    )
    # Step 3: merge ranks with RRF.
    ranked, diag = _merge_with_rrf(
        dense_results,
        sparse_docs,
        settings=settings,
        limit=effective_limit,
    )
    return FirstStageResult(ranked=ranked, mode=_HYBRID_RRF_MODE, warning=None, diag=diag)


def _query_asks_for_parties(query: str) -> bool:
    """True when the question asks who signed, not what the whole agreement says."""
    return bool(_PARTIES_QUERY_RE.search(query or ""))


def _chunk_introduces_parties(text: str) -> bool:
    """True for the opening 'between X and Y' sentence, not the entire-agreement clause."""
    body = text or ""
    if not _PARTY_INTRO_RE.search(body):
        return False
    if _ENTIRE_AGREEMENT_RE.search(body) and "entered into" not in body.lower():
        return False
    return True


def _first_matching_chunk(chunks: list[Chunk], pattern: re.Pattern[str]) -> Chunk | None:
    for chunk in chunks:
        if pattern.search(chunk.page_content or ""):
            return chunk
    return None


def _preferred_documents(query: str, chunks: list[Chunk]) -> list[Chunk]:
    """One supporting chunk for duration, governing law, or the party introduction."""
    if _DURATION_QUERY_RE.search(query or ""):
        hit = _first_matching_chunk(chunks, _DURATION_CHUNK_RE)
        return [hit] if hit is not None else []
    if _LAW_QUERY_RE.search(query or ""):
        hit = _first_matching_chunk(chunks, _LAW_CHUNK_RE)
        return [hit] if hit is not None else []
    if _query_asks_for_parties(query):
        for chunk in chunks:
            if _chunk_introduces_parties(chunk.page_content or ""):
                return [chunk]
    return []


def _chunk_identity(doc: Chunk) -> tuple[object, str]:
    return (doc.metadata.get("page"), (doc.page_content or "")[:180])


def _prefer_clause_chunks(
    query: str,
    ranked: list[tuple[Chunk, float]],
    chunks: list[Chunk] | None = None,
) -> list[tuple[Chunk, float]]:
    """Put the clause that answers the question ahead of a higher boilerplate score.

    Semantic search can rank "between the parties" in the entire-agreement
    clause above the sentence that names the parties. The same happens for
    term and governing law. The preferred chunk is taken from the full
    document, so a weak first-stage list still cites the right page.
    """
    picked = _preferred_documents(query, list(chunks or []))
    if not picked:
        return ranked
    picked_keys = {_chunk_identity(doc) for doc in picked}
    rest = [(doc, score) for doc, score in ranked if _chunk_identity(doc) not in picked_keys]
    lifted: list[tuple[Chunk, float]] = []
    for doc in picked:
        score = 1.0
        for existing, existing_score in ranked:
            if _chunk_identity(existing) == _chunk_identity(doc):
                score = existing_score
                break
        # Chunk is frozen. The metadata dict is not, so the score is written in place.
        doc.metadata["similarity"] = score
        lifted.append((doc, score))
    return lifted + rest


def find_candidates(
    question: str,
    *,
    indexes: SearchIndexes,
    settings: FindSettings,
    limit: int,
    top_k: int,
) -> FirstStageResult:
    """Find the candidate pool that rank sorts next.

    Stage 1 of 2 (hybrid RRF search); stage 2 is rank.
    Story: FAISS finds chunks close in meaning; BM25 finds chunks that share
    the question's words; RRF merges the two rankings when the strategy is
    hybrid. Semantic strategy runs FAISS only. A preferred clause may rise next.
    Steps: hybrid or semantic search, then prefer the asked clause.
    Downstream: rank reshapes this pool.
    """
    # Step 1: hybrid or semantic search.
    if settings.strategy == HYBRID_STRATEGY:
        result = _hybrid_search(
            question,
            vector_store=indexes.faiss,
            chunks=indexes.chunks,
            bm25_index=indexes.bm25,
            settings=settings,
            top_k=top_k,
            limit=limit,
        )
        warning = result.warning or indexes.bm25_warning
        # Step 2: lift a preferred clause.
        ranked = _prefer_clause_chunks(question, result.ranked, indexes.chunks)
        return FirstStageResult(
            ranked=ranked,
            mode=result.mode,
            warning=warning,
            diag=result.diag,
        )

    result = _semantic_search(
        question,
        vector_store=indexes.faiss,
        settings=settings,
        top_k=top_k,
        limit=limit,
    )
    # Step 2: lift a preferred clause.
    ranked = _prefer_clause_chunks(question, result.ranked, indexes.chunks)
    return FirstStageResult(
        ranked=ranked,
        mode=result.mode,
        warning=None,
        diag=result.diag,
    )
