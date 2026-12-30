"""Tag each chunk with the section that covers most of its text.

Story: retrieve and Sources need a section id on every chunk.
Steps: prefer the dominant in-chunk header, then page offset, then a leading clause number.
Downstream: section-aware retrieve and the hard section filter read these tags.
"""

from __future__ import annotations

import re

from ai_doc.rag.chunking.chunk import Chunk
from ai_doc.rag.chunking.headers import (
    NUMBERED_CLAUSE_RE,
    TITLE_LINE_HEADER_RE,
    _valid_numbered_header,
    _valid_title_header,
    find_legal_headers,
    slugify_title,
)


def section_at_offset(
    headers: list[tuple[int, str, str]], offset: int
) -> tuple[str | None, str | None]:
    """Section active at character offset (nearest header at or above offset)."""
    section: str | None = None
    title: str | None = None
    for start, section_id, section_title in headers:
        if start <= offset:
            section = section_id
            title = section_title or None
        else:
            break
    return section, title


def section_spans_in_chunk(text: str) -> list[tuple[str, int, int, str | None]]:
    """Return (section_id, start, end, title_snippet) spans for headers inside chunk text."""
    headers: list[tuple[int, str, str | None]] = []
    seen_at: set[int] = set()

    for match in NUMBERED_CLAUSE_RE.finditer(text or ""):
        title = match.group(2).strip()
        if not _valid_numbered_header(title):
            continue
        pos = match.start()
        if pos in seen_at:
            continue
        seen_at.add(pos)
        headers.append((pos, match.group(1), title[:80]))

    for match in TITLE_LINE_HEADER_RE.finditer(text or ""):
        title = match.group(1).strip()
        if not _valid_title_header(title):
            continue
        pos = match.start()
        if pos in seen_at:
            continue
        seen_at.add(pos)
        headers.append((pos, slugify_title(title), title))

    if not headers:
        return []
    headers.sort(key=lambda item: item[0])
    spans: list[tuple[str, int, int, str | None]] = []
    for index, (pos, section_id, title) in enumerate(headers):
        end = headers[index + 1][0] if index + 1 < len(headers) else len(text)
        spans.append((section_id, pos, end, title))
    return spans


def dominant_section_in_chunk(text: str) -> tuple[str | None, str | None]:
    """Section with the largest character span inside the chunk (R4-B.1)."""
    spans = section_spans_in_chunk(text)
    if not spans:
        return None, None
    section_id, _start, _end, title = max(spans, key=lambda item: item[2] - item[1])
    return section_id, title


def _section_from_chunk_start(text: str) -> tuple[str | None, str | None]:
    """If the chunk opens with a numbered clause, treat that as its section."""
    match = re.match(r"^\s*(\d+)\.\s+([^\n]+)", text or "")
    if not match:
        return None, None
    return match.group(1), match.group(2).strip()[:80]


def annotate_chunk_sections(
    chunks: list[Chunk],
    page_texts: dict[int, str],
) -> list[Chunk]:
    """R4-B: attach metadata.section from in-chunk headers (dominant span) + page fallback.

    Chunk is frozen, so the fields cannot be reassigned. The metadata dict is
    still mutable, and this function writes section keys on that dict in place,
    the same way the old Document path did. Callers keep the same chunk objects.
    """
    header_cache: dict[int, list[tuple[int, str, str]]] = {}
    for chunk in chunks:
        page = chunk.metadata.get("page")
        page_text = page_texts.get(page, "") if isinstance(page, int) else ""
        if isinstance(page, int) and page not in header_cache:
            header_cache[page] = find_legal_headers(page_text)

        text = chunk.page_content or ""
        pre_section = chunk.metadata.get("section")
        pre_title = chunk.metadata.get("section_title")

        section, title = dominant_section_in_chunk(text)

        if not section and pre_section:
            section, title = str(pre_section), pre_title if isinstance(pre_title, str) else None

        if not section:
            headers = header_cache.get(page, []) if isinstance(page, int) else []
            start_index = int(chunk.metadata.get("start_index", 0) or 0)
            section, title = section_at_offset(headers, start_index)

        if not section:
            section, title = _section_from_chunk_start(text)

        spans = section_spans_in_chunk(text)
        if len(spans) > 1:
            chunk.metadata["section_span"] = "multi"

        if section:
            chunk.metadata["section"] = section
        if title:
            chunk.metadata["section_title"] = title
    return chunks
