"""Phase B, document: word boxes and the snippets used to find a quote."""

from __future__ import annotations

import re

from ai_doc.rag.ingest.pdfium import PageChars
from document.boxes import WordBox

_WORD_RE = re.compile(r"[A-Za-z0-9']+")


def search_needles(quote: str) -> list[str]:
    """Longest-first snippets to look up on a page."""
    cleaned = " ".join((quote or "").split())
    if not cleaned:
        return []
    needles = [cleaned]
    if len(cleaned) > 80:
        needles.append(cleaned[:80].rsplit(" ", 1)[0] or cleaned[:80])
    words = _WORD_RE.findall(cleaned)
    if len(words) >= 4:
        needles.append(" ".join(words[:6]))
    if len(words) >= 2:
        needles.append(" ".join(words[:3]))
    seen: set[str] = set()
    ordered: list[str] = []
    for needle in needles:
        key = needle.lower()
        if key in seen or len(needle) < 3:
            continue
        seen.add(key)
        ordered.append(needle)
    return ordered


def quote_words(quote: str) -> list[str]:
    return [word.lower() for word in _WORD_RE.findall(quote or "")]


def page_words(layout: PageChars) -> list[WordBox]:
    """Word boxes for one loaded page."""
    rows: list[WordBox] = []
    characters: list[str] = []
    boxes: list[tuple[float, float, float, float, int]] = []

    def flush() -> None:
        raw = "".join(characters)
        tokens = _WORD_RE.findall(raw)
        if tokens and boxes:
            rows.append(
                WordBox(
                    x0=min(box[0] for box in boxes),
                    y0=min(box[1] for box in boxes),
                    x1=max(box[2] for box in boxes),
                    y1=max(box[3] for box in boxes),
                    word=tokens[0].lower(),
                    line=boxes[0][4],
                )
            )
        characters.clear()
        boxes.clear()

    for character, box in zip(layout.text, layout.chars, strict=True):
        if box is None or character.isspace():
            flush()
            continue
        characters.append(character)
        boxes.append((box.x0, box.y0, box.x1, box.y1, box.line))
    flush()
    return rows


def matching_word_run(page_words: list[WordBox], quote_words: list[str]) -> list[WordBox]:
    """Earliest page run that contains the quote words in order."""
    if len(quote_words) < 4 or not page_words:
        return []
    limit = len(page_words)
    for start, row in enumerate(page_words):
        if row.word != quote_words[0]:
            continue
        if start + len(quote_words) > limit:
            break
        if all(page_words[start + offset].word == word for offset, word in enumerate(quote_words)):
            return page_words[start : start + len(quote_words)]
    return []
