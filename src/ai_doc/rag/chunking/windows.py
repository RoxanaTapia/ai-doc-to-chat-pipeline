"""Overlapping character windows for one page or section.

Story
-----
chunk_pages cuts each page into windows of chunk_size characters that share
chunk_overlap characters with the next window. Breaks fall on a blank line,
then a line, then a space, then a single character.

This follows the recursive character splitter in langchain-text-splitters
1.2.0, MIT License, Copyright (c) LangChain, Inc. The code here is ours.
It keeps the separator on the next piece, strips whitespace around each
window, and finds start_index the same way, including the overlap step-back.

Steps
-----
1. Choose the coarsest separator that is present.
2. Split, leaving that separator at the start of the following piece.
3. Merge short pieces up to chunk_size, and keep a tail for the overlap.
4. When a piece is still too long, repeat with a finer separator.
5. Search the source for each window, starting just before the previous end.

Downstream
----------
chunk_pages calls split_text and stores text and start_index on a Chunk.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Coarsest first. The empty string means one character at a time.
_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", " ", "")


@dataclass(frozen=True)
class TextWindow:
    """One window of text and where it starts in the source.

    Story: a window is the text we embed and the index section tagging reads.
    Steps: hold the stripped text and the source index, nothing else.
    Downstream: chunk_pages copies both onto a Chunk.
    """

    text: str
    start_index: int


def split_text(
    text: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[TextWindow]:
    """Split one string into overlapping windows.

    Story: one page or section becomes windows a reader can embed.
    Steps: check the sizes, split, then locate each window in the source.
    Downstream: chunk_pages copies each window onto a Chunk.
    """
    # Step 1: reject sizes the windowing cannot honor.
    _check_window_sizes(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    # Step 2: break on blank lines, lines, spaces, then characters.
    chunks = _split_with_separators(
        text,
        _SEPARATORS,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    # Step 3: start_index searches forward, stepped back by the overlap.
    indexes = _start_indexes(text, chunks, chunk_overlap=chunk_overlap)
    return [
        TextWindow(text=chunk, start_index=index)
        for chunk, index in zip(chunks, indexes, strict=True)
    ]


def _check_window_sizes(*, chunk_size: int, chunk_overlap: int) -> None:
    """Reject a window size that cannot be built."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be greater than 0, got {chunk_size}")
    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap must be 0 or greater, got {chunk_overlap}")
    if chunk_overlap > chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) is larger than chunk_size ({chunk_size})"
        )


def _separator_and_finer(text: str, separators: tuple[str, ...]) -> tuple[str, tuple[str, ...]]:
    """Pick the coarsest separator that occurs, and the finer ones after it."""
    chosen = separators[-1]
    finer: tuple[str, ...] = ()
    for index, separator in enumerate(separators):
        if separator == "":
            chosen = ""
            finer = ()
            break
        if re.search(re.escape(separator), text):
            chosen = separator
            finer = separators[index + 1 :]
            break
    return chosen, finer


def _pieces_keeping_separator(text: str, separator: str) -> list[str]:
    """Split text and keep the separator at the start of the next piece.

    A captured split alternates text, separator, text. Each separator is
    glued to the piece that follows it. These separators never match an
    empty string, so the list length is odd and every separator has a pair.
    """
    if separator == "":
        return list(text)
    parts = re.split(f"({re.escape(separator)})", text)
    paired: list[str] = []
    index = 1
    while index + 1 < len(parts):
        paired.append(parts[index] + parts[index + 1])
        index += 2
    if len(parts) % 2 == 0:
        paired.append(parts[-1])
    pieces = [parts[0], *paired]
    return [piece for piece in pieces if piece]


def _window_text(pieces: list[str]) -> str | None:
    """Join pieces and strip whitespace. Drop a window that becomes empty."""
    text = "".join(pieces).strip()
    if not text:
        return None
    return text


def _drop_overlap_head(
    kept: list[str],
    *,
    kept_length: int,
    next_length: int,
    chunk_size: int,
    chunk_overlap: int,
) -> int:
    """Pop leading pieces until the tail fits the overlap and the next piece."""
    while kept_length > chunk_overlap or (
        kept_length + next_length > chunk_size and kept_length > 0
    ):
        kept_length -= len(kept[0])
        del kept[0]
    return kept_length


def _merge_short_pieces(
    pieces: list[str],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Join short pieces into windows and carry a tail into the next one.

    Story: each piece is already shorter than chunk_size. Joining them makes
    the windows. The tail of one window is the start of the next.
    Steps: add pieces until the next one would pass chunk_size, emit the
    window, then drop from the front until the tail is within chunk_overlap.
    Downstream: split_text searches these window strings for start_index.
    """
    windows: list[str] = []
    kept: list[str] = []
    kept_length = 0
    for piece in pieces:
        piece_length = len(piece)
        if kept_length + piece_length > chunk_size:
            if kept_length > chunk_size:
                logger.warning(
                    "Chunk length %s is longer than chunk_size %s",
                    kept_length,
                    chunk_size,
                )
            if kept:
                window = _window_text(kept)
                if window is not None:
                    windows.append(window)
                kept_length = _drop_overlap_head(
                    kept,
                    kept_length=kept_length,
                    next_length=piece_length,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
        kept.append(piece)
        kept_length += piece_length
    window = _window_text(kept)
    if window is not None:
        windows.append(window)
    return windows


def _split_with_separators(
    text: str,
    separators: tuple[str, ...],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Split text, merging short pieces and recursing when a piece is too long."""
    separator, finer = _separator_and_finer(text, separators)
    pieces = _pieces_keeping_separator(text, separator)
    windows: list[str] = []
    short_pieces: list[str] = []
    for piece in pieces:
        if len(piece) < chunk_size:
            short_pieces.append(piece)
            continue
        if short_pieces:
            windows.extend(
                _merge_short_pieces(
                    short_pieces,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
            )
            short_pieces = []
        if not finer:
            windows.append(piece)
        else:
            windows.extend(
                _split_with_separators(
                    piece,
                    finer,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
            )
    if short_pieces:
        windows.extend(
            _merge_short_pieces(
                short_pieces,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return windows


def _start_indexes(text: str, chunks: list[str], *, chunk_overlap: int) -> list[int]:
    """Find each window, starting the search just before the previous window ends.

    The step-back is chunk_overlap, the same distance the merge keeps as a
    tail. A repeated phrase then lands on the later copy, not the first one.
    """
    indexes: list[int] = []
    index = 0
    previous_length = 0
    for chunk in chunks:
        offset = index + previous_length - chunk_overlap
        index = text.find(chunk, max(0, offset))
        indexes.append(index)
        previous_length = len(chunk)
    return indexes
