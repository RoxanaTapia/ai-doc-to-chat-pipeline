"""Pin the ask decision tree before app.py is split into modules.

These tests walk retrieve → context guard → usage cap → refusal → generate →
error using the same building blocks the demo ask path uses. A later
move of apps/demo/answer/flow.py must keep these outcomes.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
from langchain_core.documents import Document

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
DEMO_DIR = PROJECT_ROOT / "apps" / "demo"
for folder in (SRC_DIR, DEMO_DIR):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from ai_doc.rag.citations import (  # noqa: E402
    INSUFFICIENT_CONTEXT_ANSWER,
    assemble_context,
    context_sufficient_for_query,
    visitor_refusal_answer,
)
from ai_doc.rag.config import load_retrieval_settings  # noqa: E402
from ai_doc.rag.generate import generate_answer  # noqa: E402
from ai_doc.rag.index import build_bm25_index, index_settings, sample_index_for  # noqa: E402
from ai_doc.rag.providers import DUMMY_UI_RESPONSE  # noqa: E402
from ai_doc.rag.question import apply_hard_section_context_filter  # noqa: E402
from ai_doc.rag.retrieve import (  # noqa: E402
    SearchIndexes,
    finalize_retrieval,
    first_stage_retrieval,
)
from answer.generate import ModelCallPermit, begin_model_call, reset_usage_store  # noqa: E402
from shared.page_copy import CLIENT_COPY  # noqa: E402

TERM_QUESTION = "How long does this agreement last?"
FEE_QUESTION = "What is the penalty fee amount?"


@dataclass(frozen=True)
class AskDecision:
    """What the ask path would store as the assistant message."""

    kind: str
    text: str
    mode_suffix: str | None = None


def _sample_bundle() -> dict:
    model_name, chunk_size, chunk_overlap, header_split = index_settings()
    return sample_index_for(model_name, chunk_size, chunk_overlap, header_split)


def retrieve_pages(question: str, *, bundle: dict) -> tuple[list[tuple[Document, float]], str, str]:
    """First-stage hybrid retrieve, finalize without rerank, then hard-filter context."""
    settings = load_retrieval_settings()
    config = settings.config
    bm25_index, bm25_warning = build_bm25_index(bundle["chunks"])
    first = first_stage_retrieval(
        question,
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
        question,
        candidate_pool=first.ranked,
        mode=first.mode,
        enable_reranker=False,
        rerank_predict=None,
        config=config,
    )
    context_rows, _note = apply_hard_section_context_filter(
        question,
        finalized.ranked,
        all_chunks=bundle["chunks"],
        top_k=config.top_k,
        enabled=settings.hard_context_filter,
        min_chunks=settings.context_min_chunks,
    )
    context = assemble_context(context_rows, use_page_separators=True)
    return context_rows, finalized.mode, context


def decide_after_context(
    question: str,
    *,
    context: str,
    visitor: str,
    attempt_id: str,
    context_guard: bool,
    generate,
) -> AskDecision:
    """Mirror the post-retrieve ask branches: guard, cap, generate, refusal."""
    enough, _gap = context_sufficient_for_query(question, context)
    if context_guard and not enough:
        begin_model_call(
            visitor_key=visitor,
            attempt_id=attempt_id,
            guard_skipped=True,
            already_started=False,
        )
        return AskDecision(
            kind="context_guard",
            text=INSUFFICIENT_CONTEXT_ANSWER,
            mode_suffix="context_guard",
        )

    permit = begin_model_call(
        visitor_key=visitor,
        attempt_id=attempt_id,
        guard_skipped=False,
        already_started=False,
    )
    if not permit.call_model:
        return AskDecision(kind="usage_cap", text=CLIENT_COPY["usage_cap"])

    try:
        raw = generate(context, question)
    except (RuntimeError, ValueError, OSError) as exc:
        return AskDecision(
            kind="error",
            text=f"I couldn't generate an answer right now. {exc}",
        )

    fallback = "I could not generate an answer at this time. Please try again."
    text = visitor_refusal_answer(raw or fallback, question)
    if text == INSUFFICIENT_CONTEXT_ANSWER or text != raw:
        return AskDecision(kind="refusal", text=text)
    return AskDecision(kind="answer", text=text)


def test_retrieve_finds_term_pages_on_sample_nda() -> None:
    bundle = _sample_bundle()
    rows, mode, context = retrieve_pages(TERM_QUESTION, bundle=bundle)
    assert rows
    assert "hybrid" in mode or "semantic" in mode
    assert "year" in context.lower() or "remain in effect" in context.lower()
    pages = [doc.metadata.get("page") for doc, _ in rows]
    assert all(isinstance(page, int) for page in pages)


def test_context_guard_skips_model_for_unanswerable_fee() -> None:
    reset_usage_store()
    bundle = _sample_bundle()
    _rows, _mode, context = retrieve_pages(FEE_QUESTION, bundle=bundle)
    decision = decide_after_context(
        FEE_QUESTION,
        context=context,
        visitor="char-visitor-guard",
        attempt_id="char-guard-1",
        context_guard=True,
        generate=lambda _c, _q: "should not run",
    )
    assert decision.kind == "context_guard"
    assert decision.text == INSUFFICIENT_CONTEXT_ANSWER
    assert decision.mode_suffix == "context_guard"


def test_usage_cap_blocks_model_when_permit_denies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEMO_VISITOR_HOURLY_CAP", "1")
    monkeypatch.setenv("DEMO_DAILY_CAP", "100")
    reset_usage_store()
    visitor = "char-visitor-cap"

    # Step 1: spend the only hourly slot so the next ask is blocked.
    first = begin_model_call(
        visitor_key=visitor,
        attempt_id="char-cap-spend",
        guard_skipped=False,
        already_started=False,
    )
    assert first.call_model is True

    decision = decide_after_context(
        TERM_QUESTION,
        context="Section 4. This Agreement shall remain in effect for three (3) years.",
        visitor=visitor,
        attempt_id="char-cap-blocked",
        context_guard=True,
        generate=lambda _c, _q: "3 years",
    )
    assert decision.kind == "usage_cap"
    assert decision.text == CLIENT_COPY["usage_cap"]


def test_refusal_rewrites_insufficient_model_text() -> None:
    raw = INSUFFICIENT_CONTEXT_ANSWER
    text = visitor_refusal_answer(raw, FEE_QUESTION)
    assert text == INSUFFICIENT_CONTEXT_ANSWER
    decision = AskDecision(kind="refusal", text=text)
    assert decision.kind == "refusal"


def test_dummy_generator_returns_ui_placeholder() -> None:
    reset_usage_store()
    decision = decide_after_context(
        TERM_QUESTION,
        context="Section 4. This Agreement shall remain in effect for three (3) years.",
        visitor="char-visitor-dummy",
        attempt_id="char-dummy-1",
        context_guard=True,
        generate=lambda context, question: generate_answer(context, question, dummy_mode=True),
    )
    assert decision.kind == "answer"
    assert decision.text.splitlines()[0] == DUMMY_UI_RESPONSE.splitlines()[0]


def test_error_branch_surfaces_generation_failure() -> None:
    reset_usage_store()

    def boom(_context: str, _question: str) -> str:
        raise RuntimeError("hosted model down")

    decision = decide_after_context(
        TERM_QUESTION,
        context="Section 4. This Agreement shall remain in effect for three (3) years.",
        visitor="char-visitor-error",
        attempt_id="char-error-1",
        context_guard=True,
        generate=boom,
    )
    assert decision.kind == "error"
    assert "hosted model down" in decision.text
    assert decision.text.startswith("I couldn't generate an answer right now.")


def test_model_call_permit_shape_stays_frozen() -> None:
    permit = ModelCallPermit(call_model=False, counted=False, blocked_reason="hourly")
    assert permit.call_model is False
    assert permit.blocked_reason == "hourly"
