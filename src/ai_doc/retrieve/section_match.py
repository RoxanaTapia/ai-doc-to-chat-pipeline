"""Decide whether chunk text belongs to a named section, and trim to that section.

Story: metadata can be wrong, so membership is checked from the chunk text.
Steps: look for a header, a section label, a title slug, or a section-1 definition.
Downstream: the hard filter and Sources use these checks.
"""

from __future__ import annotations

import re

from ai_doc.chunking.annotate import section_spans_in_chunk
from ai_doc.chunking.chunk import Chunk
from ai_doc.chunking.headers import slugify_title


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


def chunk_contains_section(text: str, target_section: str) -> bool:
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
    """Whether chunk text belongs to the target section (header or section-1 definition)."""
    target = str(target_section)
    if chunk_contains_section(text, target):
        return True
    if target == "1" and _looks_like_section_one_definition(text):
        return True
    return False


def extract_section_text(text: str, target_section: str) -> str | None:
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
    """Eval helper: content-aware section match for dev checklist."""
    target = str(target_section)
    if not chunk_content_matches_section(doc.page_content, target):
        return False
    trimmed = extract_section_text(doc.page_content, target)
    if trimmed and chunk_contains_section(doc.page_content, target):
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
