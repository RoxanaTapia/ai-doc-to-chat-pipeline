"""A second question in the same session replaces the sources."""

from __future__ import annotations

import pytest
import session_page as page
from session_page import (
    DEMO_DIR,
    FEE_QUESTION,
    LAW_QUESTION,
    TERM_QUESTION,
)

from ai_doc.rag.answer.citations import INSUFFICIENT_CONTEXT_ANSWER


def test_three_questions_in_one_session_each_render_a_card(stub_env) -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(DEMO_DIR / "app.py"), default_timeout=30)
    at.run(timeout=30)
    assert page.session_get(at, "enable_reranker") is False
    assert not at.exception
    assert page.session_get(at, "vector_store") is not None

    page.ask(at, TERM_QUESTION)
    assert not at.exception
    page.ask(at, FEE_QUESTION)
    assert not at.exception
    page.ask(at, LAW_QUESTION)
    assert not at.exception

    messages = page.session_get(at, "messages") or []
    assistants = [m for m in messages if m.get("role") == "assistant"]
    users = [m for m in messages if m.get("role") == "user"]
    assert len(users) == 3
    assert len(assistants) == 3
    assert all((msg.get("content") or "").strip() for msg in assistants)

    questions = page.card_questions(at)
    assert len(questions) == 3
    assert TERM_QUESTION in questions
    assert FEE_QUESTION in questions
    assert LAW_QUESTION in questions

    contents = [msg.get("content") or "" for msg in assistants]
    assert any("3 years" in text for text in contents)
    assert any("Spain" in text for text in contents)
    assert any(
        INSUFFICIENT_CONTEXT_ANSWER in text or bool(msg.get("refusal"))
        for msg, text in zip(assistants, contents, strict=True)
    )
    assert any(msg.get("refusal") for msg in assistants)
    metrics = page.session_get(at, "last_retrieval_metrics") or {}
    assert metrics.get("reranker_enabled") is False
    assert float(metrics.get("rerank_ms") or 0) == 0.0


def test_second_ask_clears_prior_sources_while_loading(
    stub_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Earlier cards stay while the next answer loads.

    Delays generation so the loading window is observable. AppTest does not
    refresh its element tree mid-script, so the test watches session flags and
    source-render calls: history is not cleared, and the first answer's sources
    are painted again before the new answer lands.
    """
    from streamlit.testing.v1 import AppTest

    import ai_doc.rag as rag
    import ai_doc.rag.answer.generate as generation
    from answer.cite import sources_panel

    at = AppTest.from_file(str(DEMO_DIR / "app.py"), default_timeout=30)
    at.run(timeout=30)
    assert not at.exception
    assert page.session_get(at, "vector_store") is not None

    page.ask(at, TERM_QUESTION)
    assert not at.exception
    assert page.page_badge_visible(at)
    assert page.inline_quote_visible(at)
    assert page.show_page_buttons(at)
    assert TERM_QUESTION in page.card_questions(at)
    assert page.session_get(at, "_answer_history_cleared") is False

    source_paint_events: list[str] = []
    real_inline = sources_panel._render_inline_sources
    real_preview = sources_panel._render_page_preview
    real_stream = generation.generate_answer_stream
    loading_snapshots: list[dict[str, object]] = []

    def _track_inline(*args, **kwargs):
        source_paint_events.append("inline")
        return real_inline(*args, **kwargs)

    def _track_preview(*args, **kwargs):
        source_paint_events.append("show_page")
        return real_preview(*args, **kwargs)

    def _delayed_stream(*args, **kwargs):
        # Given generation has started.
        # When the status row says it is looking through the document.
        # Then the snapshot is taken before the answer is written.
        loading_snapshots.append(
            {
                "cleared": page.session_get(at, "_answer_history_cleared"),
                "status": page.session_get(at, "doc_status"),
                "status_detail": page.session_get(at, "doc_status_detail"),
                "source_paints_before_answer": list(source_paint_events),
            }
        )
        yield from real_stream(*args, **kwargs)

    monkeypatch.setattr(sources_panel, "_render_inline_sources", _track_inline)
    monkeypatch.setattr(sources_panel, "_render_page_preview", _track_preview)
    monkeypatch.setattr(generation, "generate_answer_stream", _delayed_stream)
    monkeypatch.setattr(rag, "generate_answer_stream", _delayed_stream)

    paints_after_first = list(source_paint_events)
    page.ask(at, LAW_QUESTION)
    assert not at.exception
    assert loading_snapshots, "expected a mid-generation snapshot during the second ask"
    mid = loading_snapshots[0]
    assert mid["cleared"] is False
    assert mid["status"] == "answering"
    assert mid["status_detail"] == "Looking through the document"
    assert len(mid["source_paints_before_answer"]) > len(paints_after_first)

    messages = page.session_get(at, "messages") or []
    assistants = [m for m in messages if m.get("role") == "assistant"]
    assert len(assistants) == 2
    questions = page.card_questions(at)
    assert TERM_QUESTION in questions
    assert LAW_QUESTION in questions
    assert page.page_badge_visible(at)
    assert page.inline_quote_visible(at)
    assert page.show_page_buttons(at)
    assert page.session_get(at, "_answer_history_cleared") is False
    assert source_paint_events != paints_after_first


def test_followup_answer_has_no_busy_gap(stub_env, monkeypatch: pytest.MonkeyPatch) -> None:
    """Busy status must stay answering through generation until cards land."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(DEMO_DIR / "app.py"), default_timeout=30)
    at.run(timeout=30)
    assert not at.exception
    page.ask(at, TERM_QUESTION)
    assert not at.exception
    assert page.session_get(at, "doc_status") == "ready"

    trace = page.status_trace(at, monkeypatch)
    page.ask(at, LAW_QUESTION)
    assert not at.exception

    assert any(item.startswith("gen_start:answering") for item in trace)
    assert any(item.startswith("gen_end:answering") for item in trace)
    # Post-ask success rerun must still be answering (not ready) — that was the gap.
    success_reruns = [item for item in trace if item.startswith("rerun:")]
    assert success_reruns, "expected a post-ask rerun"
    assert success_reruns[-1] == "rerun:answering"

    assert page.session_get(at, "doc_status") == "ready"
    questions = page.card_questions(at)
    assert TERM_QUESTION in questions
    assert LAW_QUESTION in questions
    assistants = [
        m for m in (page.session_get(at, "messages") or []) if m.get("role") == "assistant"
    ]
    assert len(assistants) == 2
    assert "Spain" in (assistants[-1].get("content") or "")


def test_followup_refusal_has_no_busy_gap(stub_env, monkeypatch: pytest.MonkeyPatch) -> None:
    """Refusal follow-ups must also keep answering until the refusal card lands."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(DEMO_DIR / "app.py"), default_timeout=30)
    at.run(timeout=30)
    assert not at.exception
    page.ask(at, TERM_QUESTION)
    assert not at.exception

    trace = page.status_trace(at, monkeypatch)
    page.ask(at, FEE_QUESTION)
    assert not at.exception

    # Context-guard refusals may skip the model; the success rerun must still
    # leave status answering so the busy line survives until the card paints.
    success_reruns = [item for item in trace if item.startswith("rerun:")]
    assert success_reruns, f"expected a post-ask rerun; trace={trace}"
    assert success_reruns[-1] == "rerun:answering"
    assert any(
        item.startswith("gen_start:answering") or item == "rerun:answering" for item in trace
    )

    assert page.session_get(at, "doc_status") == "ready"
    assistants = [
        m for m in (page.session_get(at, "messages") or []) if m.get("role") == "assistant"
    ]
    assert len(assistants) == 2
    assert assistants[-1].get("refusal") or INSUFFICIENT_CONTEXT_ANSWER in (
        assistants[-1].get("content") or ""
    )
    assert FEE_QUESTION in page.card_questions(at)


def test_cards_never_paint_alongside_busy_line(stub_env, monkeypatch: pytest.MonkeyPatch) -> None:
    """Earlier cards stay visible for the whole busy window."""
    from streamlit.testing.v1 import AppTest

    import ai_doc.rag as rag
    import ai_doc.rag.answer.generate as generation
    from answer.cite import sources_panel

    at = AppTest.from_file(str(DEMO_DIR / "app.py"), default_timeout=30)
    at.run(timeout=30)
    assert not at.exception
    page.ask(at, TERM_QUESTION)
    assert not at.exception
    assert page.page_badge_visible(at)

    loading_snapshots: list[dict[str, object]] = []
    card_paints_while_cleared = 0
    real_stream = generation.generate_answer_stream
    real_card = sources_panel._render_answer_card
    real_inline = sources_panel._render_inline_sources
    source_paints = 0

    def _count_inline(*args, **kwargs):
        nonlocal source_paints
        source_paints += 1
        return real_inline(*args, **kwargs)

    def _guard_card(*args, **kwargs):
        nonlocal card_paints_while_cleared
        # History flag is True only between clear and the idle refill. Painting
        # a card in that window would put prior sources under the busy line.
        if page.session_get(at, "_answer_history_cleared") is True:
            card_paints_while_cleared += 1
        return real_card(*args, **kwargs)

    def _delayed_stream(*args, **kwargs):
        loading_snapshots.append(
            {
                "cleared": page.session_get(at, "_answer_history_cleared"),
                "status": page.session_get(at, "doc_status"),
                "source_paints": source_paints,
                "card_paints_while_cleared": card_paints_while_cleared,
            }
        )
        yield from real_stream(*args, **kwargs)

    monkeypatch.setattr(sources_panel, "_render_inline_sources", _count_inline)
    monkeypatch.setattr(sources_panel, "_render_answer_card", _guard_card)
    monkeypatch.setattr(generation, "generate_answer_stream", _delayed_stream)
    monkeypatch.setattr(rag, "generate_answer_stream", _delayed_stream)

    paints_before = source_paints
    page.ask(at, LAW_QUESTION)
    assert not at.exception
    assert loading_snapshots
    mid = loading_snapshots[0]
    assert mid["cleared"] is False
    assert mid["status"] == "answering"
    assert mid["source_paints"] > paints_before
    assert mid["card_paints_while_cleared"] == 0
    assert card_paints_while_cleared == 0
    assert page.session_get(at, "doc_status") == "ready"
    assert page.page_badge_visible(at)
