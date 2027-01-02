"""Retrieve the chunks that answer one question.

Front door for the retrieve package. Callers import from ``ai_doc.retrieve``.
"""

from __future__ import annotations

from .results import Retrieval, RetrievalFailed
from .retrieve import retrieve

__all__ = [
    "Retrieval",
    "RetrievalFailed",
    "retrieve",
]
