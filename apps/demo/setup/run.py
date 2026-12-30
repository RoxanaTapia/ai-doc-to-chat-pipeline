"""Setup: session keys for a new visit."""

from __future__ import annotations

from setup.env import env_bool
from setup.settings import DemoSettings


def run_setup(*, settings: DemoSettings) -> None:
    """Setup: session keys for a new visit.

    Story: every visit starts with a clean session and the knobs from config.
    Steps: session defaults, then a new browser session.
    Downstream: the document and the tour read the keys this leaves behind.
    """
    from document.upload import on_new_browser_session
    from setup.session_defaults import init_session_state

    # Step 1: session keys.
    init_session_state(
        dummy_generator_only=env_bool("USE_DUMMY_GENERATOR", False),
        retrieval_strategy_default=settings.search.strategy,
        reranker_enabled_default=settings.search.reranker_enabled,
    )
    # Step 2: a new browser session.
    on_new_browser_session()
