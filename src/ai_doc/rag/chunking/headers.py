"""Find numbered, Section-N, and title-style headers in page text.

Story: chunking and retrieve both need the same header scan.
Steps: match numbered clauses, Section labels, then title lines, then sort.
Downstream: header_split cuts pages, annotate tags chunks, retrieve matches sections.
"""

from __future__ import annotations

import re

NUMBERED_CLAUSE_RE = re.compile(r"(?m)^\s*(\d+)\.\s+(.+)$")
TITLE_LINE_HEADER_RE = re.compile(r"(?m)^\s*([A-Z][A-Za-z][A-Za-z0-9 /&'-]{0,48})\.\s*(?:\n|$)")
# Line-anchored: mid-sentence "defined in Section 1" must not become a header.
SECTION_LABEL_RE = re.compile(r"(?im)^\s*section\s+(\d+)\b")

_SKIP_TITLE_PREFIXES = (
    "Note to",
    "I ",
    "The ",
    "If ",
    "Whereas",
    "Place and",
    "Signature",
)

# TOC leaders ("Title ........ 3") and FAQ-style numbered questions are not clause headers.
_TOC_LEADER_RE = re.compile(r"\.{2,}\s*\d+\s*$")
_INTERROGATIVE_START_RE = re.compile(
    r"(?i)^(?:how|what|why|when|where|who|whom|whose|which|"
    r"does|do|did|is|are|was|were|can|could|should|will|would|may)\b"
)
_NUMBERED_LINE_RE = re.compile(r"^\s*\d+\.\s+")


def slugify_title(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
    return slug or "section"


def _valid_title_header(title: str) -> bool:
    cleaned = (title or "").strip()
    if len(cleaned) < 3:
        return False
    if any(cleaned.startswith(prefix) for prefix in _SKIP_TITLE_PREFIXES):
        return False
    if cleaned.isupper() and len(cleaned.split()) >= 3:
        return False
    words = cleaned.split()
    if len(words) >= 2:
        allowed_lower = {"of", "and", "or", "the", "a", "an"}
        significant = [word for word in words if word.lower() not in allowed_lower]
        if significant and not all(word[0].isupper() for word in significant):
            return False
    return True


def _looks_like_toc_entry(text: str) -> bool:
    """True for TOC rows with leader dots and a trailing page number."""
    return bool(_TOC_LEADER_RE.search((text or "").strip()))


def _looks_like_faq_question(text: str) -> bool:
    """True for eval/FAQ lines like 'How is X defined…?' or numbered questions."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    body = _NUMBERED_LINE_RE.sub("", cleaned, count=1).strip()
    if not body:
        return False
    if body.endswith("?"):
        return True
    return bool(_INTERROGATIVE_START_RE.match(body))


def _valid_numbered_header(title: str) -> bool:
    """Reject TOC leaders and FAQ-style fragments as numbered clause headers."""
    cleaned = (title or "").strip()
    if not cleaned:
        return False
    if _looks_like_toc_entry(cleaned):
        return False
    if _looks_like_faq_question(cleaned):
        return False
    return True


def find_legal_headers(text: str) -> list[tuple[int, str, str]]:
    """Return sorted (char_offset, section_id, title) for numbered and title-style headers."""
    headers: list[tuple[int, str, str]] = []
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

    for match in SECTION_LABEL_RE.finditer(text or ""):
        pos = match.start()
        if pos in seen_at:
            continue
        seen_at.add(pos)
        headers.append((pos, match.group(1), ""))

    for match in TITLE_LINE_HEADER_RE.finditer(text or ""):
        title = match.group(1).strip()
        if not _valid_title_header(title):
            continue
        pos = match.start()
        if pos in seen_at:
            continue
        seen_at.add(pos)
        headers.append((pos, slugify_title(title), title))

    headers.sort(key=lambda item: item[0])
    return headers


def find_section_headers(text: str) -> list[tuple[int, str, str]]:
    """Return sorted (char_offset, section_id, title_snippet) headers in page text."""
    return find_legal_headers(text)
