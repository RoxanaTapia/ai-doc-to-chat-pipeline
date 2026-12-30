"""Phase B, document: word boxes, highlight rectangles, and the page index."""

from __future__ import annotations

from dataclasses import dataclass

from ai_doc.rag.ingest.pdfium import PageChars


@dataclass(frozen=True)
class WordBox:
    """One word on the page, in PDF points, with the origin at the top left."""

    x0: float
    y0: float
    x1: float
    y1: float
    word: str
    line: int


@dataclass(frozen=True)
class HighlightRect:
    """One highlight, in PDF points, with the origin at the top left."""

    x0: float
    y0: float
    x1: float
    y1: float

    def area(self) -> float:
        """Width times height. Empty when the box is flipped."""
        return max(0.0, self.x1 - self.x0) * max(0.0, self.y1 - self.y0)

    def intersection_area(self, other: HighlightRect) -> float:
        """Area shared with ``other``."""
        x0 = max(self.x0, other.x0)
        y0 = max(self.y0, other.y0)
        x1 = min(self.x1, other.x1)
        y1 = min(self.y1, other.y1)
        if x1 <= x0 or y1 <= y0:
            return 0.0
        return (x1 - x0) * (y1 - y0)


@dataclass(frozen=True)
class PaintedPage:
    """The page image and how far down the highlight starts."""

    png: bytes
    top_ratio: float | None


@dataclass(frozen=True)
class PageQuote:
    """One loaded page and the quote rectangles found on it."""

    index: int
    layout: PageChars
    rects: list[HighlightRect]


def page_index(page_number: object) -> int | None:
    """Turn 1-based page metadata into a 0-based document index."""
    try:
        number = int(page_number)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if number <= 0:
        return None
    return number - 1
