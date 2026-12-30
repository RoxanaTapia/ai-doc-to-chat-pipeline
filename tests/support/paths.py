"""Find the repo root from any test, and load a deploy script by file path."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType


def repo_root() -> Path:
    """Directory that contains pyproject.toml."""
    here = Path(__file__).resolve()
    for parent in (here, *here.parents):
        if (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError("pyproject.toml was not found above the tests")


def load_deploy(name: str) -> ModuleType:
    """Load deploy/<name>.py without adding that folder to sys.path.

    ``name`` is a path under deploy/, such as ``first_paint/patch_index``.
    """
    relative = Path(name)
    path = repo_root() / "deploy" / relative
    if path.suffix != ".py":
        path = path.with_suffix(".py")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module
