"""Read a question for a named section and keep those chunks.

The query parse lives in query_section.py. Text matching lives in section_match.py.
The score boost lives in section_boost.py. The hard context filter lives in section_filter.py.
"""

from ai_doc.rag.retrieve.query_section import (
    _OBLIGATION_HINT_RE,
    DEFINITION_QUERY_RE,
    SECTION_IN_QUERY_RE,
    SECTION_SYMBOL_RE,
    extract_target_section,
)
from ai_doc.rag.retrieve.section_boost import (
    _doc_key,
    _section_matches,
    apply_section_aware_retrieval,
)
from ai_doc.rag.retrieve.section_filter import (
    apply_hard_section_context_filter,
    trim_document_to_section,
)
from ai_doc.rag.retrieve.section_match import (
    _looks_like_section_one_definition,
    _text_looks_on_section,
    chunk_contains_section,
    chunk_content_matches_section,
    chunk_on_section,
    extract_section_text,
)

__all__ = [
    "DEFINITION_QUERY_RE",
    "SECTION_IN_QUERY_RE",
    "SECTION_SYMBOL_RE",
    "_OBLIGATION_HINT_RE",
    "_doc_key",
    "_looks_like_section_one_definition",
    "_section_matches",
    "_text_looks_on_section",
    "apply_hard_section_context_filter",
    "apply_section_aware_retrieval",
    "chunk_contains_section",
    "chunk_content_matches_section",
    "chunk_on_section",
    "extract_section_text",
    "extract_target_section",
    "trim_document_to_section",
]
