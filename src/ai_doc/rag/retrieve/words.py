"""Word search against the BM25 index.

Story: chunks that share the question's words join the meaning hits.
Steps: tokenize the question, score the corpus, keep the top fetch_k chunks.
Downstream: merge_with_rrf fuses these ranks with the meaning ranks.
"""

from __future__ import annotations

from ai_doc.rag.chunking.chunk import Chunk
from ai_doc.rag.index.bm25 import tokenize_for_bm25


def word_search(
    question: str,
    *,
    chunks: list[Chunk],
    bm25_index,
    fetch_k: int,
) -> list[Chunk]:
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


def can_word_search(*, bm25_index, query_tokens: list[str]) -> bool:
    """True when BM25 and query tokens are both usable for a word search."""
    return bm25_index is not None and bool(query_tokens)
