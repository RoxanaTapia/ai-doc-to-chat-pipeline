"""Step 2: one ready-made question and one Ask button."""

from __future__ import annotations

import streamlit as st

from ai_doc.rag import resolve_llm_provider_name
from setup.session_keys import DUMMY_GENERATOR_ONLY
from setup.settings import DemoSettings
from shared.page_chrome import render_privacy_badge
from shared.page_copy import STARTER_CHIPS, privacy_summary_for_provider

from .scripted import advance_if_answered, queue_scripted, run_queued_lookup
from .state import CHECK


def render_ask_step(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """One question. No box, no chips, no model menu.

    Story: the visitor asks the term question the sample can answer.
    Steps: show the card, run a queued look-up, then move to the page.
    Downstream: the page step shows the answer and the cited passage.
    """
    question = STARTER_CHIPS[0]["question"]
    advance_if_answered(question)
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)
    st.title("Ask a question")
    st.markdown(f'<p class="app-script-q">{question}</p>', unsafe_allow_html=True)
    # Step 1: the only filled button.
    if st.button("Ask", key="script_ask_term", type="primary"):
        queue_scripted(question, then_step=CHECK)
        st.rerun()
    provider = resolve_llm_provider_name(dummy_mode=st.session_state[DUMMY_GENERATOR_ONLY])
    render_privacy_badge(provider, label=privacy_summary_for_provider(provider))
    # Step 2: look the question up. The card waits for the next step.
    run_queued_lookup(settings=settings, show_sidebar=show_sidebar)
