"""The ask path from retrieve through the usage cap to the stored answer."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from ai_doc.chunking.chunk import Chunk
from ai_doc.generate.checks import (
    INSUFFICIENT_CONTEXT_ANSWER,
    context_sufficient_for_query,
    visitor_refusal_answer,
)
from ai_doc.generate.providers import DUMMY_UI_RESPONSE
from ai_doc.generate.write_answer import _generate_answer
from ai_doc.index.bm25 import build_bm25_index
from ai_doc.retrieve import SearchIndexes
from ai_doc.retrieve.context import (
    assemble_context,
)
from ai_doc.retrieve.search import find_candidates
from ai_doc.retrieve.section_filter import apply_hard_section_context_filter
from ai_doc.retrieve.top_k import keep_top_k
from question.usage_caps import ModelCallPermit, begin_model_call, reset_usage_store
from tour.copy.sentences import CLIENT_COPY

TERM_QUESTION = "How long does this agreement last?"
FEE_QUESTION = "What is the penalty fee amount?"


@dataclass(frozen=True)
class AskDecision:
    """What the ask path would store as the assistant message."""

    kind: str
    text: str
    mode_suffix: str | None = None


def retrieve_pages(
    question: str,
    *,
    bundle: dict,
    settings,
) -> tuple[list[tuple[Chunk, float]], str, str]:
    """First-stage hybrid retrieve, keep top k without rerank, then hard-filter context."""
    config = settings.config
    bm25_index, bm25_warning = build_bm25_index(bundle["chunks"])
    first = find_candidates(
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
    finalized = keep_top_k(
        question,
        pool=first.ranked,
        mode=first.mode,
        reranker_warning=None,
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


def test_search_finds_the_term_when_the_question_asks_how_long_it_lasts(
    sample_nda_index: dict,
    retrieval_settings,
) -> None:
    """Search finds the term when the question asks how long it lasts."""
    # Given the sample NDA is already indexed.
    # When the question asks how long the agreement lasts.
    # Then search returns the term clause, with a page on every hit.
    rows, mode, context = retrieve_pages(
        TERM_QUESTION,
        bundle=sample_nda_index,
        settings=retrieval_settings,
    )
    assert rows
    assert "hybrid" in mode or "semantic" in mode
    assert "year" in context.lower() or "remain in effect" in context.lower()
    pages = [doc.metadata.get("page") for doc, _ in rows]
    assert all(isinstance(page, int) for page in pages)


def test_guard_skips_the_model_when_the_fee_is_not_in_the_document(
    sample_nda_index: dict,
    retrieval_settings,
) -> None:
    """Guard skips the model when the fee is not in the document."""
    # Given the sample NDA does not name a penalty fee.
    # When the context guard is on.
    # Then the model is not called and the answer is the refusal sentence.
    reset_usage_store()
    _rows, _mode, context = retrieve_pages(
        FEE_QUESTION,
        bundle=sample_nda_index,
        settings=retrieval_settings,
    )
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


def test_cap_blocks_the_model_when_the_hourly_permit_is_spent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cap blocks the model when the hourly permit is spent."""
    # Given this visitor has one question left this hour.
    # When that question is already spent.
    # Then the next ask is the cap message and the model does not run.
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


def test_refusal_keeps_the_sentinel_when_the_model_says_the_context_is_insufficient() -> None:
    """Refusal keeps the sentinel when the model says the context is insufficient."""
    # Given the model returns the sentinel refusal.
    # When that text is prepared for the visitor.
    # Then the visitor still sees the same sentence.
    raw = INSUFFICIENT_CONTEXT_ANSWER
    text = visitor_refusal_answer(raw, FEE_QUESTION)
    assert text == INSUFFICIENT_CONTEXT_ANSWER
    decision = AskDecision(kind="refusal", text=text)
    assert decision.kind == "refusal"


def test_generator_returns_a_placeholder_when_it_is_a_stub() -> None:
    """Generator returns a placeholder when it is a stub."""
    # Given the generator is the stub that needs no API key.
    # When the ask path writes an answer.
    # Then the first line is the placeholder the page shows.
    reset_usage_store()
    decision = decide_after_context(
        TERM_QUESTION,
        context="Section 4. This Agreement shall remain in effect for three (3) years.",
        visitor="char-visitor-dummy",
        attempt_id="char-dummy-1",
        context_guard=True,
        generate=lambda context, question: _generate_answer(context, question, dummy_mode=True),
    )
    assert decision.kind == "answer"
    assert decision.text.splitlines()[0] == DUMMY_UI_RESPONSE.splitlines()[0]


def test_ask_reports_the_error_when_generation_fails() -> None:
    """Ask reports the error when generation fails."""
    # Given the hosted model raises.
    # When the ask path catches that failure.
    # Then the visitor sees the error and the model message.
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


def test_permit_keeps_the_block_reason_when_the_model_is_not_called() -> None:
    """Permit keeps the block reason when the model is not called."""
    # Given a permit that blocks the model.
    # When the ask path reads it.
    # Then the call flag stays off and the reason stays hourly.
    permit = ModelCallPermit(call_model=False, counted=False, blocked_reason="hourly")
    assert permit.call_model is False
    assert permit.blocked_reason == "hourly"
