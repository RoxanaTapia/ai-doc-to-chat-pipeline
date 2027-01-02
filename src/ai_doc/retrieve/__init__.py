"""Retrieve the chunks that answer one question.

Front door for the retrieve package. Callers import from ``ai_doc.retrieve``.
"""

from __future__ import annotations

from .results import Retrieval, RetrievalFailed, SearchIndexes
from .retrieve import retrieve
from .settings import (
    DedupeSettings,
    FindSettings,
    NarrowSettings,
    RankSettings,
    RerankerSettings,
    RetrieveSettings,
    SectionBoostSettings,
    load_retrieve_settings,
)

__all__ = [
    "DedupeSettings",
    "FindSettings",
    "NarrowSettings",
    "RankSettings",
    "RerankerSettings",
    "Retrieval",
    "RetrievalFailed",
    "RetrieveSettings",
    "SearchIndexes",
    "SectionBoostSettings",
    "load_retrieve_settings",
    "retrieve",
]
