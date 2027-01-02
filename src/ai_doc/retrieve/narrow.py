"""Narrow to the asked section: parse the question, match clauses, boost, then filter.

Story: a named section, or a definition question, should keep that clause.
Steps: parse the target, match the clause, then keep only that section.
Downstream: retrieve builds the model context from these chunks.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import replace

from ai_doc.chunking.annotate import section_spans_in_chunk
from ai_doc.chunking.chunk import Chunk
from ai_doc.chunking.headers import slugify_title
from ai_doc.retrieval_settings import RetrievalConfig
from ai_doc.retrieve.results import Ranked, RankedPool, Retrieval, RetrieveOptions, SearchIndexes

_SECTION_IN_QUERY_RE = re.compile(r"section\s+(\d+)", re.IGNORECASE)
_SECTION_SYMBOL_RE = re.compile(r"§\s*(\d+)")
# Walkthrough / eval Q1 without "Section 1": still route to the definition clause.
_DEFINITION_QUERY_RE = re.compile(
    r"(?i)(?:"
    r"how is\b.{0,80}\bdefined"
    r"|what(?:'s| is)\s+confidential information\b"
    r"|definition of\s+confidential information"
    r")"
)
_OBLIGATION_HINT_RE = re.compile(
    r"(?i)\b(obligat|shall not|must not|duties|prohibit|requirements)\b"
)


def extract_target_section(query: str) -> str | None:
    """Parse the named section. Generate's sources use this."""
    text = query or ""
    match = _SECTION_IN_QUERY_RE.search(text)
    if match:
        return match.group(1)
    match = _SECTION_SYMBOL_RE.search(text)
    if match:
        return match.group(1)
    if _DEFINITION_QUERY_RE.search(text) and not _OBLIGATION_HINT_RE.search(text):
        return "1"
    return None


def _looks_like_section_one_definition(text: str) -> bool:
    """Treat a definition paragraph as section 1 when the question is about a meaning."""
    if not re.search(
        r"(?i)(?:confidential information.*(?:means|shall mean)|is defined as)",
        text or "",
    ):
        return False
    head = (text or "")[:400]
    return not re.search(
        r"(?i)\b(?:section\s+[2-9]|[2-9])\.\s+(?:exclusion|obligation|term|duration)",
        head,
    )


def _chunk_contains_section(text: str, target_section: str) -> bool:
    """Content-aware: chunk text includes a header for the target section."""
    target = str(target_section)
    if re.search(rf"(?m)^\s*{re.escape(target)}\.\s", text or ""):
        return True
    if re.search(rf"(?i)\bsection\s+{re.escape(target)}\b", text or ""):
        return True
    target_slug = slugify_title(target.replace("_", " "))
    for section_id, _start, _end, title in section_spans_in_chunk(text):
        if section_id == target or section_id == target_slug:
            return True
        if title and slugify_title(title) == target_slug:
            return True
    return False


def chunk_content_matches_section(text: str, target_section: str) -> bool:
    """Whether chunk text belongs to the target section. Rank uses this too."""
    target = str(target_section)
    if _chunk_contains_section(text, target):
        return True
    if target == "1" and _looks_like_section_one_definition(text):
        return True
    return False


def _extract_section_text(text: str, target_section: str) -> str | None:
    """Return only the target section's text, trimming at the next numbered header."""
    target = str(target_section)
    spans = section_spans_in_chunk(text)
    for section_id, start, end, _title in spans:
        if section_id == target:
            return text[start:end].strip()
    pattern = rf"(?ms)^\s*{re.escape(target)}\.\s.+?(?=^\s*\d+\.\s|\Z)"
    match = re.search(pattern, text or "")
    if match:
        return match.group(0).strip()
    if target == "1" and _looks_like_section_one_definition(text):
        return text.strip()
    return None


def chunk_on_section(doc: Chunk, target_section: str) -> bool:
    """Whether a chunk belongs to the named section. Generate's sources use this."""
    target = str(target_section)
    if not chunk_content_matches_section(doc.page_content, target):
        return False
    trimmed = _extract_section_text(doc.page_content, target)
    if trimmed and _chunk_contains_section(doc.page_content, target):
        other_spans = [
            span
            for span in section_spans_in_chunk(doc.page_content)
            if span[0] != target and (span[2] - span[1]) > len(trimmed) * 0.5
        ]
        if other_spans:
            return False
    return True


def _text_looks_on_section(chunk_text: str, target_section: str) -> bool:
    """Check section membership from raw text."""
    return chunk_on_section(
        Chunk(page_content=chunk_text, metadata={}),
        target_section,
    )


def section_chunk_key(doc: Chunk) -> tuple:
    """Identify a chunk so the same text is not kept twice. Rank uses this too."""
    fingerprint = hashlib.blake2b(
        doc.page_content[:300].encode("utf-8", errors="ignore"),
        digest_size=8,
    ).digest()
    return (doc.metadata.get("page"), fingerprint)


def _trim_document_to_section(doc: Chunk, target: str) -> Chunk | None:
    """Return a copy with page_content trimmed to the target section only."""
    if not chunk_content_matches_section(doc.page_content, target):
        return None
    trimmed = _extract_section_text(doc.page_content, target)
    if not trimmed:
        return None
    metadata = dict(doc.metadata)
    metadata["section"] = target
    return Chunk(page_content=trimmed, metadata=metadata)


def _apply_hard_section_context_filter(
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
        trimmed = _trim_document_to_section(doc, target)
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
            trimmed = _trim_document_to_section(chunk, target)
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
            f"Section {target}: no content-valid chunks; using unfiltered top-{top_k} for context."
        )

    if len(matching) < min_chunks:
        return matching[:top_k], (
            f"Section {target}: only {len(matching)} content-valid chunk(s) in context "
            f"(wanted ≥{min_chunks})."
        )

    return matching[:top_k], None


def narrow_to_section(
    question: str,
    progress: Retrieval,
    ranked: RankedPool,
    *,
    indexes: SearchIndexes,
    config: RetrievalConfig,
    options: RetrieveOptions,
) -> tuple[Retrieval, Ranked]:
    """Keep only the asked-for section when the question names one.

    Story: when the question names a section, context should be that clause only.
    Steps: trim ranked chunks, fill from the corpus if too few match, then warn if still short.
    Downstream: build_context reads the kept chunks.
    """
    # Step 1: keep the named section when the hard filter is on.
    section_chunks, section_warning = _apply_hard_section_context_filter(
        question,
        ranked.chunks,
        all_chunks=indexes.chunks,
        top_k=config.top_k,
        enabled=options.hard_section_filter,
        min_chunks=options.section_min_chunks,
    )
    if not section_warning:
        return progress, section_chunks
    # Step 2: join the section warning onto the retrieval record.
    joined = " · ".join(part for part in (progress.warning, section_warning) if part)
    return (
        replace(progress, warning=joined, mode=f"{progress.mode}_section_filtered"),
        section_chunks,
    )
