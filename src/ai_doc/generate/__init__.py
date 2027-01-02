"""Write a checked, cited answer.

Front door for the generate stage. Callers import from ``ai_doc.generate``.
"""

from __future__ import annotations

from .generate import generate

__all__ = [
    "generate",
]
