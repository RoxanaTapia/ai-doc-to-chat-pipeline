"""Pick a separator and split text while keeping that separator.

Story: windows break on a blank line first, then a line, then a space, then a character.
Steps: choose the coarsest separator present, then glue it to the next piece.
Downstream: merge_windows joins short pieces into overlapping windows.
"""

from __future__ import annotations

import re

# Coarsest first. The empty string means one character at a time.
_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", " ", "")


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
