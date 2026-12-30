"""Phase A, setup: session keys, presentation locks, and the developer sidebar."""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from setup.env import dev_toggle_allowed, env_bool, presentation_mode
from setup.session_keys import DEVELOPER_MODE, ENABLE_RERANKER
from setup.settings import DemoSettings
from setup.sidebar import render_sidebar


def run_setup(*, settings: DemoSettings) -> bool:
    """Phase A: session keys, presentation locks, and the developer sidebar.

    Story: every visit starts with a clean session and the right presentation mode.
    Steps: session defaults, a new browser session, the mode lock, then the sidebar.
    Downstream: the document and the tour read the keys this leaves behind.
    """
    from document.upload import on_new_browser_session
    from setup.session_defaults import init_session_state

    # Step 1: session keys.
    init_session_state(
        developer_mode=presentation_mode() == "developer",
        dummy_generator_only=env_bool("USE_DUMMY_GENERATOR", False),
        retrieval_strategy_default=settings.search.strategy,
        reranker_enabled_default=settings.search.reranker_enabled,
    )
    # Step 2: a new browser session.
    on_new_browser_session()
    # Step 3: presentation lock and the client ask guards.
    apply_presentation_mode_lock()
    apply_client_ask_guards()
    # Step 4: the developer sidebar, when it is allowed.
    return render_sidebar(settings=settings)


def apply_presentation_mode_lock(
    *, toggle_allowed: Callable[[], bool] = dev_toggle_allowed
) -> None:
    """Pin UI mode from APP_PRESENTATION_MODE when the dev toggle is hidden.

    Prevents clients on VPS from seeing or enabling developer controls.
    """
    if toggle_allowed():
        return
    st.session_state[DEVELOPER_MODE] = presentation_mode() == "developer"


def apply_client_ask_guards() -> None:
    """Skip the cross-encoder on the pilot so the first question can reach the model."""
    if st.session_state[DEVELOPER_MODE]:
        return
    st.session_state[ENABLE_RERANKER] = False
