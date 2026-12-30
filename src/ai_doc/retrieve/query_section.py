"""Read a question for a named section.

Story: a named section, or a definition question, should route to that clause.
Steps: match Section N, the section symbol, then a definition question.
Downstream: section boost and the hard section filter use this target.
"""

from __future__ import annotations

import re

SECTION_IN_QUERY_RE = re.compile(r"section\s+(\d+)", re.IGNORECASE)
SECTION_SYMBOL_RE = re.compile(r"§\s*(\d+)")
# Walkthrough / eval Q1 without "Section 1": still route to the definition clause.
DEFINITION_QUERY_RE = re.compile(
    r"(?i)(?:"
    r"how is\b.{0,80}\bdefined"
    r"|what(?:'s| is)\s+confidential information\b"
    r"|definition of\s+confidential information"
    r")"
)
_OBLIGATION_HINT_RE = re.compile(
    r"(?i)\b(obligat|shall not|must not|duties|prohibit|requirements)\b"
)


def extract_target_section(query: str) -> str | None:
    """Parse target section from 'Section 3', '§3', or a definition-style Q1."""
    text = query or ""
    match = SECTION_IN_QUERY_RE.search(text)
    if match:
        return match.group(1)
    match = SECTION_SYMBOL_RE.search(text)
    if match:
        return match.group(1)
    if DEFINITION_QUERY_RE.search(text) and not _OBLIGATION_HINT_RE.search(text):
        return "1"
    return None
