"""Phase B, document: render a PDF page with the cited passage highlighted."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass

from PIL import Image, ImageChops, ImageDraw

from ai_doc.rag.ingest.pdfium import PageChars, read_page_chars, render_page_png

_WORD_RE = re.compile(r"[A-Za-z0-9']+")

# Glyph boxes sit inside the line. Two points above, and one point on the other edges.
_HIGHLIGHT_PAD_TOP = 2.0
_HIGHLIGHT_PAD = 1.0
# Yellow marker. Multiply keeps the text readable.
_HIGHLIGHT_RGB = (255, 234, 114)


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


def count_pages(pdf_bytes: bytes) -> int:
    """How many pages the PDF has. Zero when the file cannot be opened.

    Story: the document view needs every page, not only page 1.
    Steps: probe page images until one is missing. The locked helper does the read.
    Downstream: the thumbnail strip builds one cell per page.
    """
    if not pdf_bytes or render_page_png(pdf_bytes, 0, scale=0.05) is None:
        return 0
    # Step 1: find a page index past the end.
    high = 1
    while high < 512 and render_page_png(pdf_bytes, high, scale=0.05) is not None:
        high *= 2
    # Step 2: the last index that still renders.
    low = high // 2
    while low + 1 < high:
        mid = (low + high) // 2
        if render_page_png(pdf_bytes, mid, scale=0.05) is None:
            high = mid
        else:
            low = mid
    return low + 1


def page_index(page_number: object) -> int | None:
    """Turn 1-based page metadata into a 0-based document index."""
    try:
        number = int(page_number)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if number <= 0:
        return None
    return number - 1


def _search_needles(quote: str) -> list[str]:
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


def _quote_words(quote: str) -> list[str]:
    return [word.lower() for word in _WORD_RE.findall(quote or "")]


def _page_words(layout: PageChars) -> list[WordBox]:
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


def _matching_word_run(page_words: list[WordBox], quote_words: list[str]) -> list[WordBox]:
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


def _pad_box(layout: PageChars, box: list[float]) -> HighlightRect:
    """Grow a glyph box so the marker covers the line."""
    x0, y0, x1, y1 = box
    return HighlightRect(
        x0=max(0.0, x0 - _HIGHLIGHT_PAD),
        y0=max(0.0, y0 - _HIGHLIGHT_PAD_TOP),
        x1=min(layout.width, x1 + _HIGHLIGHT_PAD),
        y1=min(layout.height, y1 + _HIGHLIGHT_PAD),
    )


def _collapsed(text: str) -> tuple[str, list[int]]:
    """Collapse whitespace to single spaces, and map each kept character back."""
    pieces: list[str] = []
    mapping: list[int] = []
    in_space = False
    for index, character in enumerate(text):
        if character.isspace():
            if pieces and not in_space:
                pieces.append(" ")
                mapping.append(index)
                in_space = True
            continue
        pieces.append(character)
        mapping.append(index)
        in_space = False
    if pieces and pieces[-1] == " ":
        pieces.pop()
        mapping.pop()
    return "".join(pieces), mapping


def _literal_span(text: str, needle: str) -> tuple[int, int] | None:
    """Character span of ``needle`` on the page, ignoring line breaks."""
    collapsed, mapping = _collapsed(text)
    target = " ".join(needle.split())
    if len(target) < 3 or not mapping:
        return None
    at = collapsed.find(target)
    if at < 0 or at + len(target) > len(mapping):
        return None
    start = mapping[at]
    end = mapping[at + len(target) - 1] + 1
    return start, end


def _rects_covering(
    layout: PageChars,
    boxes: list[tuple[float, float, float, float, int]],
) -> list[HighlightRect]:
    """One padded rectangle per line."""
    lines: dict[int, list[float]] = {}
    for x0, y0, x1, y1, line in boxes:
        current = lines.get(line)
        if current is None:
            lines[line] = [x0, y0, x1, y1]
            continue
        current[0] = min(current[0], x0)
        current[1] = min(current[1], y0)
        current[2] = max(current[2], x1)
        current[3] = max(current[3], y1)
    return [_pad_box(layout, box) for box in lines.values()]


def _literal_rects(layout: PageChars, needle: str) -> list[HighlightRect]:
    """Rectangles for a literal phrase. Empty when the phrase is not on the page."""
    span = _literal_span(layout.text, needle)
    if span is None:
        return []
    start, end = span
    boxes: list[tuple[float, float, float, float, int]] = []
    for box in layout.chars[start:end]:
        if box is None:
            continue
        boxes.append((box.x0, box.y0, box.x1, box.y1, box.line))
    return _rects_covering(layout, boxes)


def _line_rects(layout: PageChars, matches: list[WordBox]) -> list[HighlightRect]:
    """One rectangle per line so the highlight covers the whole passage."""
    boxes = [(box.x0, box.y0, box.x1, box.y1, box.line) for box in matches]
    return _rects_covering(layout, boxes)


def _open_quote(quote: str) -> str | None:
    """The excerpt when an ellipsis cuts it before the sentence ends.

    A trailing ellipsis is how a cut source quote is stored. A quote that
    already ends on a period, question mark, or exclamation stays as it is.
    """
    cleaned = " ".join((quote or "").split())
    body = ""
    for mark in ("…", "..."):
        if cleaned.endswith(mark):
            body = cleaned[: -len(mark)].rstrip()
            break
    if not body or body[-1] in ".!?":
        return None
    return body


def _extend_to_sentence(text: str, end: int) -> int:
    """Move ``end`` forward to the end of the current sentence."""
    limit = min(len(text), end + 600)
    for index in range(end, limit):
        if text[index] in ".!?":
            return index + 1
    return end


def _heading_line(line: str) -> bool:
    """A blank line or a section title, not a wrapped sentence."""
    cleaned = line.strip()
    if not cleaned:
        return True
    return cleaned.lower().startswith("section ")


def _sentence_start(text: str, start: int) -> int:
    """Walk back to the start of the sentence, stopping at a heading line."""
    cursor = start
    while cursor > 0:
        prev = text[cursor - 1]
        if prev in ".!?":
            break
        if prev == "\n":
            line_start = text.rfind("\n", 0, cursor - 1) + 1
            if _heading_line(text[line_start : cursor - 1]):
                break
        cursor -= 1
    while cursor < start and text[cursor].isspace():
        cursor += 1
    return cursor


def _sentence_rects(layout: PageChars, prefix: str) -> list[HighlightRect]:
    """Rectangles for the whole sentence that contains ``prefix``."""
    span = _literal_span(layout.text, prefix)
    if span is None:
        return []
    start, end = span
    start = _sentence_start(layout.text, start)
    end = _extend_to_sentence(layout.text, end)
    boxes: list[tuple[float, float, float, float, int]] = []
    for box in layout.chars[start:end]:
        if box is None:
            continue
        boxes.append((box.x0, box.y0, box.x1, box.y1, box.line))
    return _rects_covering(layout, boxes)


def _quote_mark(layout: PageChars, quote: str) -> list[HighlightRect]:
    """Rectangles for the source quote, extended when the quote is cut."""
    cleaned = " ".join((quote or "").split())
    if not cleaned:
        return []
    # Step 1: a cut quote grows to the sentence end before any shorter hit.
    prefix = _open_quote(cleaned)
    if prefix:
        extended = _sentence_rects(layout, prefix)
        if extended:
            return extended
    full = _literal_rects(layout, cleaned)
    if full:
        return full
    words = _quote_words(cleaned)
    run = _matching_word_run(_page_words(layout), words)
    if run:
        return _line_rects(layout, run)
    for needle in _search_needles(cleaned)[1:]:
        hits = _literal_rects(layout, needle)
        if hits:
            return hits
    return []


def _drawn_sentence_rects(layout: PageChars, answer: str) -> list[HighlightRect]:
    """Rectangles for sentences the answer uses that are printed on the page.

    A section title is left as the quote highlighter already painted it.
    """
    rects: list[HighlightRect] = []
    for line in (answer or "").splitlines():
        for piece in re.split(r"(?<=[.!?])\s+", line):
            cleaned = " ".join(piece.split()).strip(" -*•")
            if len(cleaned) < 24 or cleaned.lower().startswith("section "):
                continue
            rects.extend(_literal_rects(layout, cleaned))
    return rects


def _highlight_rects(layout: PageChars, quote: str, answer: str = "") -> list[HighlightRect]:
    """Find quote rectangles on a loaded page.

    A full-string hit wins. A quote cut mid-sentence (for example at
    "customer lists,") still covers the whole sentence. Sentences the
    answer also draws on are marked too. When the excerpt does not match
    as one string (a heading glued on, or a dash the page does not use),
    the word run still highlights every line of the passage instead of
    the first few words.
    """
    rects = _quote_mark(layout, quote)
    rects.extend(_drawn_sentence_rects(layout, answer))
    return rects


def _search_page(
    *, pdf_bytes: bytes, page_number: object, quote: str, answer: str = ""
) -> PageQuote | None:
    """Load one page and search the quote on that load.

    Story: the chip, the scroll ratio, and the painter share one page read.
    Steps: open the page, then match the quote on that layout.
    Downstream: the public preview helpers paint or measure these rectangles.
    """
    if not pdf_bytes:
        return None
    # Step 1: one load of the page characters.
    index = page_index(page_number)
    if index is None:
        return None
    layout = read_page_chars(pdf_bytes, index)
    if layout is None:
        return None
    # Step 2: search that layout once.
    return PageQuote(index=index, layout=layout, rects=_highlight_rects(layout, quote, answer))


def highlight_rects(
    pdf_bytes: bytes, page_number: object, quote: str, answer: str = ""
) -> list[HighlightRect]:
    """Find quote rectangles on a page. Empty when the page or the passage is missing.

    Story: the preview marks the cited sentence, including when a heading is glued on.
    Steps: load the page, match the quote, pad each line.
    Downstream: the PNG painter and the scroll ratio use these rectangles.
    """
    found = _search_page(pdf_bytes=pdf_bytes, page_number=page_number, quote=quote, answer=answer)
    if found is None:
        return []
    return found.rects


def highlight_top_ratio(pdf_bytes: bytes, page_number: object, quote: str) -> float | None:
    """Fraction down the page where the highlight starts, for scrolling it into view."""
    found = _search_page(pdf_bytes=pdf_bytes, page_number=page_number, quote=quote)
    if found is None:
        return None
    return _top_ratio(found)


def _paint_highlights(png: bytes, rects: list[HighlightRect], *, scale: float) -> bytes:
    """Multiply a yellow marker onto the page so the text stays dark."""
    image = Image.open(io.BytesIO(png)).convert("RGB")
    overlay = Image.new("RGB", image.size, (255, 255, 255))
    draw = ImageDraw.Draw(overlay)
    for rect in rects:
        draw.rectangle(
            (
                int(rect.x0 * scale),
                int(rect.y0 * scale),
                int(rect.x1 * scale),
                int(rect.y1 * scale),
            ),
            fill=_HIGHLIGHT_RGB,
        )
    painted = ImageChops.multiply(image, overlay)
    buffer = io.BytesIO()
    painted.save(buffer, format="PNG")
    return buffer.getvalue()


def _top_ratio(found: PageQuote) -> float | None:
    """Fraction down the page where the highlight starts."""
    if not found.rects:
        return None
    height = found.layout.height or 1.0
    top = min(rect.y0 for rect in found.rects)
    return max(0.0, min(0.95, top / height))


def painted_page(
    pdf_bytes: bytes,
    page_number: object,
    quote: str,
    *,
    answer: str = "",
    scale: float = 1.6,
) -> PaintedPage | None:
    """PNG of the page with the quote marked, plus the scroll ratio.

    Story: the source chip opens the page with the passage marked.
    Steps: render the page, search the quote once, multiply a yellow marker on top.
    Downstream: the sources panel shows the PNG and scrolls to the marker.
    """
    if not pdf_bytes:
        return None
    index = page_index(page_number)
    if index is None:
        return None
    # Step 1: the page image. A missing page stops here.
    png = render_page_png(pdf_bytes, index, scale=scale)
    if png is None:
        return None
    # Step 2: one load of the characters, then one search for the quote.
    found = _search_page(pdf_bytes=pdf_bytes, page_number=page_number, quote=quote, answer=answer)
    if found is None or not found.rects:
        return PaintedPage(png=png, top_ratio=None)
    # Step 3: paint the marker without covering the glyphs.
    return PaintedPage(
        png=_paint_highlights(png, found.rects, scale=scale),
        top_ratio=_top_ratio(found),
    )


def render_highlighted_page(
    pdf_bytes: bytes,
    page_number: object,
    quote: str,
    *,
    scale: float = 1.6,
) -> bytes | None:
    """PNG of ``page_number`` with ``quote`` highlighted, or None if the page is missing.

    Story: the source chip opens the page with the passage marked.
    Steps: render the page, find the quote, multiply a yellow marker on top.
    Downstream: the sources panel shows the PNG and scrolls to the marker.
    """
    painted = painted_page(pdf_bytes, page_number, quote, scale=scale)
    if painted is None:
        return None
    return painted.png
