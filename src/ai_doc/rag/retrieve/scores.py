"""Score helpers shared by stage 1 search and stage 2 rerank."""

from __future__ import annotations

import hashlib

from langchain_core.documents import Document

# Fingerprint length for stable document identity across retrieval stages.
_DOC_KEY_FINGERPRINT_CHARS = 300
# Tolerance below which normalized score ranges are treated as identical.
_SCORE_NORMALIZATION_EPSILON = 1e-12


def doc_key(doc: Document) -> tuple[str | int, str | int, str]:
    """Stable key for merging dense and sparse retrieval results."""
    stable_fingerprint = hashlib.blake2b(
        doc.page_content[:_DOC_KEY_FINGERPRINT_CHARS].encode("utf-8", errors="ignore"),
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
    if maximum - minimum <= _SCORE_NORMALIZATION_EPSILON:
        return [1.0 for _ in scores]
    return [(score - minimum) / (maximum - minimum) for score in scores]
