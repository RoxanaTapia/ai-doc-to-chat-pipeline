"""Read demo source files from a test."""

from __future__ import annotations

from tests.paths import repo_root

DEMO_DIR = repo_root() / "apps" / "demo"


def demo_text(*names: str) -> str:
    """Source of the named demo modules, joined in paint order."""
    return "\n".join((DEMO_DIR / name).read_text(encoding="utf-8") for name in names)
