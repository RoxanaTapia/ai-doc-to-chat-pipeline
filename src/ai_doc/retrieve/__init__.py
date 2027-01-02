"""Retrieve the chunks that answer one question.

Front door for the retrieve package. Callers import from ``ai_doc.retrieve``.
"""

from __future__ import annotations

from ai_doc.retrieval_settings import RetrievalConfig

from .indexes import FinalizeResult, FirstStageResult, RerankResult, SearchIndexes
from .results import Retrieval, RetrievalFailed, RetrieveOptions
from .retrieve import retrieve

__all__ = [
    "FinalizeResult",
    "FirstStageResult",
    "RerankResult",
    "Retrieval",
    "RetrievalConfig",
    "RetrievalFailed",
    "RetrieveOptions",
    "SearchIndexes",
    "retrieve",
]
