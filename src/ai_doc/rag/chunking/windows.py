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

Separator choice lives in separators.py. Window merge lives in merge_windows.py.
Start indexes live in locate.py.
"""

from __future__ import annotations

from dataclasses import dataclass

from ai_doc.rag.chunking.locate import _start_indexes
from ai_doc.rag.chunking.merge_windows import (
    _drop_overlap_head,
    _merge_short_pieces,
    _window_text,
)
from ai_doc.rag.chunking.merge_windows import logger as logger
from ai_doc.rag.chunking.separators import (
    _SEPARATORS,
    _pieces_keeping_separator,
    _separator_and_finer,
)

__all__ = [
    "TextWindow",
    "_SEPARATORS",
    "_check_window_sizes",
    "_drop_overlap_head",
    "_merge_short_pieces",
    "_pieces_keeping_separator",
    "_separator_and_finer",
    "_split_with_separators",
    "_start_indexes",
    "_window_text",
    "logger",
    "split_text",
]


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
