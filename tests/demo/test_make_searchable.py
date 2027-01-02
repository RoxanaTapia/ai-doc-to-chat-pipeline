"""The demo indexes a PDF through the engine entry, not the four stage modules."""

from __future__ import annotations

import ast

from paths import repo_root

MAKE_SEARCHABLE = repo_root() / "apps" / "demo" / "document" / "make_searchable.py"
_STAGE_MODULES = frozenset(
    {
        "ai_doc.ingest.pages",
        "ai_doc.chunking.sections",
        "ai_doc.index.sample",
        "ai_doc.chunking.chunk",
    }
)


def test_make_searchable_calls_the_engine_entry() -> None:
    """make_searchable imports build_index and none of the four stage modules."""
    tree = ast.parse(MAKE_SEARCHABLE.read_text(encoding="utf-8"), filename=str(MAKE_SEARCHABLE))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
    assert "ai_doc.build_index" in imported
    assert imported.isdisjoint(_STAGE_MODULES)
