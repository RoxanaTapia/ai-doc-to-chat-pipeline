"""Phase A, setup: session defaults, presentation-mode guards, and the developer sidebar."""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from ai_doc.rag import load_generation_config, resolve_llm_provider_name
from setup.session_keys import (
    DEVELOPER_MODE,
    DUMMY_GENERATOR_ONLY,
    ENABLE_OCR,
    ENABLE_RERANKER,
    RETRIEVAL_STRATEGY,
    USE_PAGE_SEPARATORS,
)
from setup.settings import DemoSettings, dev_toggle_allowed, env_bool, presentation_mode
from shared.page_chrome import (
    paint_client_footer,
    render_privacy_badge,
    render_sidebar_footer,
    render_sidebar_pitch,
)

_PROVIDER_CAPTION = {
    "anthropic": "Anthropic",
    "openai": "OpenAI",
    "xai": "xAI",
}
PROVIDER_MODEL_KEY = {
    "anthropic": "anthropic_model",
    "openai": "openai_model",
    "xai": "xai_model",
}


def run_setup(*, settings: DemoSettings) -> bool:
    """Phase A: session keys, presentation locks, and the developer sidebar."""
    from document.upload import on_new_browser_session
    from setup.session_defaults import init_session_state

    init_session_state(
        developer_mode=presentation_mode() == "developer",
        dummy_generator_only=env_bool("USE_DUMMY_GENERATOR", False),
        retrieval_strategy_default=settings.retrieval_strategy_default,
        reranker_enabled_default=settings.reranker_enabled_default,
    )
    on_new_browser_session()
    apply_presentation_mode_lock()
    apply_client_ask_guards()
    return render_sidebar(settings=settings)


def apply_presentation_mode_lock(
    *, toggle_allowed: Callable[[], bool] = dev_toggle_allowed
) -> None:
    """
    Pin UI mode from APP_PRESENTATION_MODE when the dev toggle is hidden.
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


def render_sidebar(
    *,
    settings: DemoSettings,
    toggle_allowed: Callable[[], bool] = dev_toggle_allowed,
) -> bool:
    """Paint the developer sidebar and say whether it is on screen.

    Story: operators and developers get a sidebar with mode, retrieval, and
    model controls. Visitors on the pilot never see it.
    Steps: pitch and exit, the mode toggle, developer options, then the footer.
    Downstream: the hero hides the sidebar chrome and the page footer only
    paints when this returns False.
    """
    show_sidebar = bool(st.session_state[DEVELOPER_MODE] or toggle_allowed())
    if not show_sidebar:
        return False
    # Step 1: pitch and the way out.
    render_sidebar_pitch()
    st.sidebar.link_button("Exit demo", "/invite/exit")
    if toggle_allowed() or st.session_state[DEVELOPER_MODE]:
        st.sidebar.divider()
    # Step 2: the opt-in presentation toggle.
    if toggle_allowed():
        _render_mode_toggle()
    # Step 3: developer-only knobs.
    if st.session_state[DEVELOPER_MODE]:
        _render_advanced_options(settings=settings)
        _render_retrieval_controls(settings=settings)
        _render_model_id_caption()
    # Step 4: generator caption and repo link.
    render_sidebar_footer(
        generator_label=active_generator_label(st.session_state[DUMMY_GENERATOR_ONLY]),
        github_url=settings.github_url,
    )
    return True


def _render_mode_toggle() -> None:
    st.session_state[DEVELOPER_MODE] = st.sidebar.toggle(
        "Developer mode (show retrieval debug)",
        value=st.session_state[DEVELOPER_MODE],
        help=(
            "ON: show retrieval ranking and chunk diagnostics. "
            "OFF: cleaner client-facing presentation."
        ),
    )
    st.sidebar.caption(
        f"Presentation mode: {'Developer' if st.session_state[DEVELOPER_MODE] else 'Client'}"
    )


def _render_advanced_options(*, settings: DemoSettings) -> None:
    with st.sidebar.expander("Advanced options", expanded=False):
        st.session_state[ENABLE_OCR] = st.toggle(
            "Enable OCR for scanned pages",
            value=st.session_state[ENABLE_OCR],
            help="Attempts OCR only on pages with little/no extractable text.",
        )
        st.session_state[USE_PAGE_SEPARATORS] = st.checkbox(
            "Use page separators in context",
            value=st.session_state[USE_PAGE_SEPARATORS],
            help="Adds page labels between chunks when assembling context for generation.",
        )
        st.session_state[DUMMY_GENERATOR_ONLY] = st.checkbox(
            "Use dummy generator only (for testing)",
            value=st.session_state[DUMMY_GENERATOR_ONLY],
            help=(
                "Used only when LLM_PROVIDER is unset. ON: placeholder answers. "
                "OFF: Claude (the default hosted model). "
                "Non-empty LLM_PROVIDER (anthropic, openai, or xai) always wins."
            ),
        )
        st.caption(
            f"**Chunking:** header split **{'ON' if settings.split_on_legal_headers else 'OFF'}** "
            f"· size={settings.chunk_size} · overlap={settings.chunk_overlap}"
        )
        st.caption(
            f"**Retrieval defaults:** {settings.retrieval_strategy_default} · "
            f"dedupe {'ON' if settings.dedupe_similar_chunks else 'OFF'} · "
            f"context guard {'ON' if settings.context_sufficiency_guard else 'OFF'}"
        )


def _render_retrieval_controls(*, settings: DemoSettings) -> None:
    st.session_state[RETRIEVAL_STRATEGY] = st.sidebar.selectbox(
        "Retrieval strategy",
        options=["semantic", "hybrid"],
        index=0 if st.session_state[RETRIEVAL_STRATEGY] == "semantic" else 1,
        help=(
            "semantic: dense vector search only. hybrid: dense + BM25 with reciprocal rank fusion."
        ),
    )
    st.session_state[ENABLE_RERANKER] = st.sidebar.checkbox(
        "Enable cross-encoder reranker",
        value=st.session_state[ENABLE_RERANKER],
        help=(
            "Second-stage reranking of top candidates using a cross-encoder "
            f"({settings.reranker_model_name})."
        ),
    )


def _render_model_id_caption() -> None:
    provider = resolve_llm_provider_name(st.session_state[DUMMY_GENERATOR_ONLY])
    generation_config = load_generation_config()
    model_key = PROVIDER_MODEL_KEY.get(provider)
    model = generation_config.get(model_key) if model_key else None
    if model:
        st.sidebar.caption(f"API id: `{model}`")


def active_generator_label(dummy_mode: bool) -> str:
    """Calm caption for the active generation backend (no secrets)."""
    provider = resolve_llm_provider_name(dummy_mode=dummy_mode)
    if provider == "dummy":
        return "Dummy · UI placeholder (no LLM)"
    settings = load_generation_config()
    caption = _PROVIDER_CAPTION.get(provider)
    model_key = PROVIDER_MODEL_KEY.get(provider)
    if caption and model_key:
        model_id = str(settings.get(model_key) or "")
        return f"{caption} · {_human_model_label(provider=provider, model=model_id)}"
    return provider


def _human_model_label(*, provider: str, model: str) -> str:
    """Buyer-facing model name; keep API ids out of the sidebar caption.

    Story: the sidebar says which model is answering, in plain words.
    Steps: match the provider, then a known model id.
    Downstream: ``active_generator_label`` puts this next to the vendor name.
    """
    raw = (model or "").strip()
    lower = raw.lower()
    # Step 1: Claude names.
    if provider == "anthropic":
        if "haiku-4-5" in lower or lower.startswith("claude-haiku-4-5"):
            return "Claude Haiku 4.5"
        if "haiku" in lower:
            return "Claude Haiku"
        if "sonnet" in lower:
            return "Claude Sonnet"
        if "opus" in lower:
            return "Claude Opus"
        return "Claude"
    # Step 2: OpenAI names.
    if provider == "openai":
        if "4.1-mini" in lower or lower.startswith("gpt-4.1-mini"):
            return "GPT-4.1 mini"
        return raw or "OpenAI"
    # Step 3: Grok names.
    if provider == "xai":
        if "grok-4.7" in lower:
            return "Grok 4.7"
        if "grok" in lower:
            return "Grok"
        return raw or "Grok"
    return raw or provider


def render_client_footer(*, show_sidebar: bool) -> None:
    """Visitors get Privacy, then the kit footer. The sidebar carries the footer otherwise."""
    if show_sidebar:
        return
    # Step 1: the dialog link. It does not sit in the header, so opening it
    # does not push the document card.
    render_privacy_badge(
        resolve_llm_provider_name(dummy_mode=st.session_state[DUMMY_GENERATOR_ONLY])
    )
    paint_client_footer()
