"""Peel trailing TOC, FAQ, and note lines off a section body.

Story: a section body should not keep a table of contents or a FAQ prompt.
Steps: walk from the end, collect bleed lines, return the clean body and the bleed.
Downstream: header_split stores peeled bleed as a notes chunk.
"""

from __future__ import annotations

import re

from ai_doc.rag.chunking.headers import (
    _NUMBERED_LINE_RE,
    _looks_like_faq_question,
    _looks_like_toc_entry,
)

_NOTE_FOR_RE = re.compile(r"(?i)^note for\b")


def _is_bleed_line(line: str) -> bool:
    """Lines that should not stick to a section body (TOC rows, FAQ prompts, note banners)."""
    stripped = (line or "").strip()
    if not stripped:
        return False
    if _NOTE_FOR_RE.match(stripped):
        return True
    if _looks_like_toc_entry(stripped):
        return True
    if _NUMBERED_LINE_RE.match(stripped) and _looks_like_faq_question(stripped):
        return True
    return False


def _peel_trailing_bleed(text: str) -> tuple[str, str]:
    """
    Peel trailing TOC/FAQ/note lines from a section body.

    Returns (clean_body, bleed_text). Bleed is empty when nothing was peeled.
    """
    lines = (text or "").splitlines()
    if not lines:
        return "", ""

    bleed_start = len(lines)
    index = len(lines) - 1
    while index >= 0:
        stripped = lines[index].strip()
        if not stripped:
            index -= 1
            continue
        if _is_bleed_line(lines[index]):
            bleed_start = index
            index -= 1
            continue
        break

    while bleed_start > 0 and not lines[bleed_start - 1].strip():
        bleed_start -= 1

    body = "\n".join(lines[:bleed_start]).strip()
    bleed = "\n".join(lines[bleed_start:]).strip()
    return body, bleed
