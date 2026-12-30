"""Keep only chunks from the named section so the model is not fed the wrong clause.

Story: when the question names a section, context should be that clause only.
Steps: trim ranked chunks, fill from the corpus if too few match, then warn if still short.
Downstream: retrieve builds the model context from these chunks.
"""

from __future__ import annotations

from ai_doc.chunking.chunk import Chunk
from ai_doc.retrieve.query_section import extract_target_section
from ai_doc.retrieve.section_boost import section_chunk_key
from ai_doc.retrieve.section_match import (
    chunk_content_matches_section,
    extract_section_text,
)


def trim_document_to_section(doc: Chunk, target: str) -> Chunk | None:
    """Return a copy with page_content trimmed to the target section only."""
    if not chunk_content_matches_section(doc.page_content, target):
        return None
    trimmed = extract_section_text(doc.page_content, target)
    if not trimmed:
        return None
    metadata = dict(doc.metadata)
    metadata["section"] = target
    return Chunk(page_content=trimmed, metadata=metadata)


def apply_hard_section_context_filter(
    query: str,
    ranked: list[tuple[Chunk, float]],
    *,
    all_chunks: list[Chunk] | None,
    top_k: int,
    enabled: bool = True,
    min_chunks: int = 2,
) -> tuple[list[tuple[Chunk, float]], str | None]:
    """Keep only chunks from the named section so the model is not fed the wrong clause."""
    target = extract_target_section(query)
    if not enabled or not target or not ranked:
        return ranked[:top_k], None

    def _prepare(doc: Chunk, score: float) -> tuple[Chunk, float] | None:
        trimmed = trim_document_to_section(doc, target)
        if trimmed is None:
            return None
        return trimmed, score

    matching: list[tuple[Chunk, float]] = []
    for doc, score in ranked:
        prepared = _prepare(doc, score)
        if prepared:
            matching.append(prepared)

    if len(matching) < min_chunks and all_chunks:
        seen = {section_chunk_key(doc) for doc, _score in matching}
        for chunk in all_chunks:
            if not chunk_content_matches_section(chunk.page_content, target):
                continue
            trimmed = trim_document_to_section(chunk, target)
            if trimmed is None:
                continue
            key = section_chunk_key(trimmed)
            if key in seen:
                continue
            seen.add(key)
            matching.append((trimmed, 0.0))
            if len(matching) >= min_chunks:
                break

    if not matching:
        return ranked[:top_k], (
            f"Section {target}: no content-valid chunks — using unfiltered top-{top_k} for context."
        )

    if len(matching) < min_chunks:
        return matching[:top_k], (
            f"Section {target}: only {len(matching)} content-valid chunk(s) in context "
            f"(wanted ≥{min_chunks})."
        )

    return matching[:top_k], None
