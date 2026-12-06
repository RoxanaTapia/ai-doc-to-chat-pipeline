#!/usr/bin/env python3
"""Time the first sample-NDA answer, cold and warm.

Cold: libraries are imported, then the starter question builds the embedding
model and the index as part of the ask.

Warm: ``warm_sample_index()`` runs first, which is what the container does
before it listens. The clock then covers only the question.

The generator is the dummy placeholder, so the times are the index and
retrieval wait, not a hosted model. Reranking stays off, matching the client
demo. Prints ``cold_s`` and ``warm_s``.

Run from the repo root:

    PYTHONPATH=src:apps/demo python scripts/measure_first_answer.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ai_doc.rag.chunking.chunk import Chunk

ROOT = Path(__file__).resolve().parents[1]
QUESTION = "How long does this agreement last?"


def _pythonpath() -> str:
    src = ROOT / "src"
    demo = ROOT / "apps" / "demo"
    current = os.environ.get("PYTHONPATH", "")
    parts = [str(src), str(demo)]
    if current:
        parts.append(current)
    return os.pathsep.join(parts)


def load_sample_index() -> dict:
    """Build or reuse the sample NDA FAISS index for this process."""
    from ai_doc.rag.index.sample import index_settings, sample_index_for

    model_name, chunk_size, chunk_overlap, header_split = index_settings()
    return sample_index_for(model_name, chunk_size, chunk_overlap, header_split)


def find_pages(bundle: dict) -> list[tuple[Chunk, float]]:
    """Run first-stage hybrid retrieval, then finalize without the reranker."""
    from ai_doc.rag.config import load_retrieval_settings
    from ai_doc.rag.index.bm25 import build_bm25_index
    from ai_doc.rag.retrieve import SearchIndexes, finalize_retrieval, find_candidates

    settings = load_retrieval_settings()
    config = settings.config
    bm25_index, bm25_warning = build_bm25_index(bundle["chunks"])
    first_stage = find_candidates(
        QUESTION,
        strategy="hybrid",
        indexes=SearchIndexes(
            faiss=bundle["vector_store"],
            bm25=bm25_index,
            bm25_warning=bm25_warning,
            chunks=bundle["chunks"],
        ),
        config=config,
        limit=config.top_k,
    )
    finalized = finalize_retrieval(
        QUESTION,
        candidate_pool=first_stage.ranked,
        mode=first_stage.mode,
        enable_reranker=False,
        rerank_predict=None,
        config=config,
    )
    return finalized.ranked


def cut_context(bundle: dict, ranked: list[tuple[Chunk, float]]) -> str:
    """Apply the hard section filter and assemble page-separated context."""
    from ai_doc.rag.answer.citations import assemble_context
    from ai_doc.rag.config import load_retrieval_settings
    from ai_doc.rag.retrieve.question import apply_hard_section_context_filter

    settings = load_retrieval_settings()
    context_rows, _note = apply_hard_section_context_filter(
        QUESTION,
        ranked,
        all_chunks=bundle["chunks"],
        top_k=settings.config.top_k,
        enabled=settings.hard_context_filter,
        min_chunks=settings.context_min_chunks,
    )
    return assemble_context(context_rows, use_page_separators=True)


def check_context_is_enough(context: str) -> bool:
    """True when the assembled context can answer the starter question."""
    from ai_doc.rag.answer.citations import context_sufficient_for_query

    enough, _gap = context_sufficient_for_query(QUESTION, context)
    return enough


def answer_from_context(context: str) -> str:
    """Dummy generator answer from context, or the insufficient-context refusal."""
    from ai_doc.rag.answer.citations import INSUFFICIENT_CONTEXT_ANSWER
    from ai_doc.rag.answer.generate import generate_answer

    if not check_context_is_enough(context):
        return INSUFFICIENT_CONTEXT_ANSWER
    return generate_answer(context, QUESTION, dummy_mode=True)


def answer_question() -> str:
    """One client-style ask against the sample NDA. Builds the index if needed.

    Story: match the demo ask path without Streamlit, so cold and warm times
    are comparable.
    Steps: load sample index, find pages, cut context, check enough, answer.
    Downstream: the parent process prints cold_s / warm_s from child runs.
    """
    # --- Phase A: load sample index ---
    bundle = load_sample_index()
    # --- Phase B: find pages ---
    ranked = find_pages(bundle)
    # --- Phase C: cut context ---
    context = cut_context(bundle, ranked)
    # --- Phase D: check context is enough, then answer ---
    return answer_from_context(context)


def _child(mode: str) -> int:
    os.environ["USE_DUMMY_GENERATOR"] = "1"
    os.environ.pop("LLM_PROVIDER", None)
    os.environ.pop("DEMO_STUB_LLM", None)
    os.environ.pop("USE_STUB_EMBEDDINGS", None)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # Import before the clock so cold time is the index load, not interpreter start.
    import ai_doc.rag.index.sample as sample_index

    if mode == "warm":
        bundle = sample_index.warm_sample_index()
        if bundle is None:
            print("warm start failed", file=sys.stderr)
            return 1
    started = time.perf_counter()
    text = answer_question()
    elapsed = time.perf_counter() - started
    if not (text or "").strip():
        print("empty answer", file=sys.stderr)
        return 1
    print(f"{elapsed:.3f}")
    print(text.splitlines()[0], file=sys.stderr)
    return 0


def _run(mode: str) -> tuple[float, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = _pythonpath()
    env["MEASURE_CHILD"] = mode
    env["USE_DUMMY_GENERATOR"] = "1"
    env.pop("LLM_PROVIDER", None)
    env.pop("DEMO_STUB_LLM", None)
    env.pop("USE_STUB_EMBEDDINGS", None)
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--child", mode],
        cwd=str(ROOT),
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    seconds = float(completed.stdout.strip().splitlines()[-1])
    preview = (completed.stderr or "").strip().splitlines()
    return seconds, preview[-1] if preview else ""


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["--child"]:
        return _child(args[1])
    cold_s, cold_preview = _run("cold")
    warm_s, warm_preview = _run("warm")
    print(f"cold_s={cold_s:.3f}")
    print(f"warm_s={warm_s:.3f}")
    print(f"cold_answer={cold_preview}")
    print(f"warm_answer={warm_preview}")
    print(f"question={QUESTION}")
    print("generator=dummy")
    print("reranker=off")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
