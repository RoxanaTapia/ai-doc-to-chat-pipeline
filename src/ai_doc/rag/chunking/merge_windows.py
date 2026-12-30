"""Join short pieces into overlapping windows.

Story: each piece is already shorter than chunk_size. Joining them makes the windows.
Steps: add pieces until the next would pass chunk_size, emit, then keep an overlap tail.
Downstream: split_text searches these window strings for start_index.
"""

from __future__ import annotations

import logging

logger = logging.getLogger("ai_doc.rag.chunking.windows")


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
