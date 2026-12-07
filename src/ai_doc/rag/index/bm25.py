"""Build a BM25 word index over the current chunks."""

from __future__ import annotations

import re

from ai_doc.rag.chunking.chunk import Chunk

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def tokenize_for_bm25(text: str) -> list[str]:
    return TOKEN_RE.findall((text or "").lower())


def build_bm25_index(chunks: list[Chunk]) -> tuple[object | None, str | None]:
    """Build a BM25 index for the current chunk set."""
    if not chunks:
        return None, "No chunks available for BM25 indexing."
    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        return None, (
            "Hybrid retrieval requires `rank-bm25`. "
            "Install it with `pip install -r requirements.txt`."
        )
    tokenized_corpus = [tokenize_for_bm25(doc.page_content) for doc in chunks]
    return BM25Okapi(tokenized_corpus), None
