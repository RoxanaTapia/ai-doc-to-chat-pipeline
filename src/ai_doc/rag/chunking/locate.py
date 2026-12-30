"""Find where each window starts in the source text.

Story: section tagging reads start_index, so each window must map back to the page.
Steps: search forward from just before the previous window end, stepped back by the overlap.
Downstream: chunk_pages stores start_index on the chunk.
"""

from __future__ import annotations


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
