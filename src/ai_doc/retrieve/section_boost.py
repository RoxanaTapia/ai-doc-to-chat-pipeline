"""Prefer chunks from the named section when the question asks for one.

Story: after ranking, matching chunks get a score boost and fill the top-k first.
Steps: parse the target, boost matches, keep unknown chunks, then drop duplicates.
Downstream: keep_top_k applies this when section-aware retrieval is on.
"""

from __future__ import annotations

import hashlib

from ai_doc.chunking.chunk import Chunk
from ai_doc.retrieve.query_section import extract_target_section
from ai_doc.retrieve.section_match import chunk_content_matches_section


def section_chunk_key(doc: Chunk) -> tuple:
    """Identify a chunk so the same text is not kept twice."""
    fingerprint = hashlib.blake2b(
        doc.page_content[:300].encode("utf-8", errors="ignore"),
        digest_size=8,
    ).digest()
    return (doc.metadata.get("page"), fingerprint)


def _section_matches(doc: Chunk, target: str) -> bool:
    """Metadata or content confirms the chunk belongs to the target section."""
    if chunk_content_matches_section(doc.page_content, target):
        return True
    return str(doc.metadata.get("section") or "") == target


def apply_section_aware_retrieval(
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
