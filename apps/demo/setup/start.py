"""Setup: start a visit. Session keys, then a new browser."""

from __future__ import annotations

from question.usage_caps import start_question_retention
from setup.dev_switches import dummy_generator_only
from setup.session import init_session_state
from setup.settings import DemoSettings


def start_session(*, settings: DemoSettings) -> None:
    """Start a visit: create keys, then detect a new browser.

    Story: every visit starts with a clean session and the knobs from config.
    Steps: create keys, then detect a new browser session.
    Downstream: the document and the tour read the keys this leaves behind.
    """
    from pdf.take_upload import on_new_browser_session

    # Step 0: drop stored questions older than the keep window, once per process.
    start_question_retention()
    # Step 1: create keys.
    init_session_state(
        dummy_generator_only=dummy_generator_only(),
        retrieval_strategy_default=settings.retrieve.find.strategy,
        reranker_enabled_default=settings.retrieve.rank.reranker.enabled,
    )
    # Step 2: detect a new browser session.
    on_new_browser_session()
