#!/usr/bin/env python3
"""Warm the sample NDA index, then start Streamlit in this same process.

Story: the index and embedding model live on this process. Starting Streamlit
in-process keeps them ready, so the first question does not build them.
Steps: put the demo on the import path, warm the sample index, hand off to Streamlit.
Downstream: the image CMD runs this file. Tests call main() with Streamlit stubbed.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

logger = logging.getLogger("warm_start")


def repo_root() -> Path:
    """Directory that contains pyproject.toml, above deploy/start."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError("pyproject.toml was not found above warm_start.py")


def prepare_import_path() -> Path:
    """Put the demo and the core on the import path before either is loaded.

    Story: Streamlit and the core are imported after this, so both paths must
    already be on sys.path and PYTHONPATH.
    Steps: find the repo root, prepend src and the demo, keep tokenizer threads off.
    """
    root = repo_root()
    src = root / "src"
    demo = root / "apps" / "demo"
    # Step 1: this process imports the demo and the core next.
    for entry in (str(demo), str(src)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    pythonpath = os.environ.get("PYTHONPATH", "")
    parts = [str(src), str(demo)]
    if pythonpath:
        parts.append(pythonpath)
    os.environ["PYTHONPATH"] = os.pathsep.join(parts)
    # Step 2: tokenizers stay single-threaded, matching the image env.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    return root


def serve_streamlit(script: Path, args: list[str]) -> None:
    """Hand off to Streamlit without leaving this process (the warm cache stays)."""
    from streamlit.web import cli as stcli

    sys.argv = ["streamlit", "run", str(script), *args]
    stcli.main()


def main(argv: list[str] | None = None) -> None:
    """Warm the sample index, then start the demo.

    Story: a cold first question used to build the index. This run builds it first.
    Steps: set the import path, warm the sample, start Streamlit in this process.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = list(sys.argv[1:] if argv is None else argv)
    # Step 1: imports below need src and the demo on the path.
    root = prepare_import_path()
    os.chdir(root)
    from ai_doc.rag.index.sample import warm_sample_index

    # Step 2: the sample index, when the PDF is present.
    started = time.perf_counter()
    bundle = warm_sample_index()
    if bundle is not None:
        logger.info(
            "Sample NDA index ready (%s chunks, %.2fs). Starting the demo.",
            len(bundle["chunks"]),
            time.perf_counter() - started,
        )
    # Step 3: Streamlit stays in this process so the warm cache is reused.
    serve_streamlit(root / "apps" / "demo" / "app.py", args)


if __name__ == "__main__":
    main()
