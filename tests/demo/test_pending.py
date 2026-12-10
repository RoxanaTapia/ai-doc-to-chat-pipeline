"""Unit checks for #207 ask-pending delivery (st.html + theme, not the index patch)."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from paths import repo_root

PROJECT_ROOT = repo_root()
DEMO_DIR = PROJECT_ROOT / "apps" / "demo"


def _ask_js() -> str:
    from shared.theme import ask_pending_source

    return ask_pending_source()


DEPLOY_DIR = PROJECT_ROOT / "deploy"


def test_pending_script_leaves_the_first_load_alone() -> None:
    """First-load patch stays as on main; ask-pending must not be wired into it."""
    boot_css = (DEPLOY_DIR / "streamlit_boot.css").read_text(encoding="utf-8")
    boot_js = (DEPLOY_DIR / "streamlit_boot.js").read_text(encoding="utf-8")
    patcher = (DEPLOY_DIR / "patch_streamlit_index.py").read_text(encoding="utf-8")
    assert "app-ask-pending" not in boot_css
    assert "app-ask-pending" not in boot_js
    assert "ask_pending" not in patcher
    assert "ai-doc-boot.js" not in patcher
    assert "Looking through the document" not in boot_css


def test_ask_pending_js_guards_and_failsafe() -> None:
    js = _ask_js()
    # A raw '<' inside the payload starts an HTML tag and DOMPurify drops the script.
    assert "<" not in js
    assert "__appAskBootBound" in js
    assert "app-ask-pending" in js
    assert "app-ask-done" in js
    assert "st-key-ask_submit" in js
    assert "st-key-chip_" in js
    assert "__APP_ASK_TEST_HOOKS" in js
    assert "__APP_ASK_FAILSAFE_MS" in js
    assert "setTimeout" in js
    assert "restoreFully" not in js
    assert "data-ask-cap" in js
    assert "isComposing" in js
    assert "event.button" in js
    assert "trimmedAskValue" in js
    assert "requestAnimationFrame" in js
    assert "app-typing" in js
    assert "st-key-answer_card_" in js
    assert "NumpadEnter" in js
    assert "status.textContent" not in js
    assert 'status.className = "app-status' not in js
    assert 'getElementById("app-ask-busy")' not in js


def test_theme_busy_uses_css_var_not_literal_copy() -> None:
    from shared.page_copy import CLIENT_COPY
    from shared.theme import _THEME_CSS, inject_theme

    assert "app-ask-pending" in _THEME_CSS
    assert "app-status::before" in _THEME_CSS
    assert "var(--app-doc-answering)" in _THEME_CSS
    assert 'content: "Looking through the document"' not in _THEME_CSS
    assert "stElementContainer:has(.app-status)" in _THEME_CSS
    assert "transition: none !important" in _THEME_CSS
    app_src = (DEMO_DIR / "answer" / "cite" / "cards.py").read_text(encoding="utf-8")
    render_at = app_src.find("card_key=_card_paint_key(")
    marker_at = app_src.find('id="app-ask-done"')
    assert render_at != -1 and marker_at != -1
    assert render_at < marker_at
    assert CLIENT_COPY["doc_answering"] == "Looking through the document"
    src = (DEMO_DIR / "shared" / "theme" / "__init__.py").read_text(encoding="utf-8")
    assert "unsafe_allow_javascript=True" in src
    assert "inject_ask_pending_client" in src
    assert "busy_label" in src
    assert inject_theme.__name__ == "inject_theme"
    chrome = (DEMO_DIR / "shared" / "page_chrome.py").read_text(encoding="utf-8")
    assert 'busy_label=CLIENT_COPY["doc_answering"]' in chrome


def test_app_timing_specificity_beats_markdown_p() -> None:
    from shared.theme import _THEME_CSS

    assert '[data-testid="stMarkdownContainer"] p.app-timing' in _THEME_CSS
    assert "font-size: 0.9rem !important" in _THEME_CSS
    assert "color: var(--app-muted) !important" in _THEME_CSS


def test_stock_streamlit_has_no_pending_script_in_the_index() -> None:
    """Ask-pending must not require rewriting Streamlit's installed index."""
    index = Path(st.__file__).resolve().parent / "static" / "index.html"
    text = index.read_text(encoding="utf-8")
    assert "app-ask-pending" not in text
    assert "Looking through the document" not in text
