"""How much of a target highlight a set of hits covers."""

from __future__ import annotations


def covered_area(targets: list, hits: list) -> float:
    """Sum of intersection area between each target rect and the hits."""
    covered = 0.0
    for target in targets:
        for hit in hits:
            covered += target.intersection_area(hit)
    return covered
