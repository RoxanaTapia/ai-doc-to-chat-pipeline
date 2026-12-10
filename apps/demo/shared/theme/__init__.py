"""Shared, theme: load the demo CSS and the ask-pending client into the page.

Kit tokens, light and dark, keyed on data-theme. The boot patch sets that
attribute before first paint. Ask-pending CSS lives in theme.css and loads with
the theme. Busy copy is supplied at inject time via ``--app-doc-answering``.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

_THEME_DIR = Path(__file__).resolve().parent
_ASK_PENDING_JS = _THEME_DIR / "ask_pending.js"
_THEME_CSS = (_THEME_DIR / "theme.css").read_text(encoding="utf-8")
_HIDE_SIDEBAR_CSS = (_THEME_DIR / "hide_sidebar.css").read_text(encoding="utf-8")


def inject_theme(*, hide_sidebar: bool = True, busy_label: str | None = None) -> None:
    """Inject demo theme CSS once per render (Streamlit-safe).

    ``busy_label`` sets ``--app-doc-answering`` from shared.page_copy so the CSS busy
    line stays in sync with the server status string.
    """
    label = busy_label if busy_label else "Looking through the document"
    root = f":root {{ --app-doc-answering: {_css_string_literal(label)}; }}\n"
    # @import has to be the first line of the style tag or the browser drops it.
    font = (
        '@import url("https://fonts.googleapis.com/css2?family=Fraunces:'
        'ital,opsz,wght@0,9..144,520;0,9..144,640;1,9..144,520&display=swap");\n'
    )
    css = font + root + _THEME_CSS + (_HIDE_SIDEBAR_CSS if hide_sidebar else "")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    inject_ask_pending_client()


def inject_ask_pending_client() -> None:
    """Load ask-pending JS via Streamlit 1.54 ``st.html`` (no site-packages patch).

    The file must not contain raw ``<`` (even in comments): that starts an HTML
    tag inside the inlined ``<script>`` payload and DOMPurify drops the script.
    """
    js = _ASK_PENDING_JS.read_text(encoding="utf-8")
    if "<" in js:
        raise ValueError("ask_pending.js must not contain '<' (breaks st.html script tags)")
    # Avoid f-string braces in the JS body; concatenate instead.
    st.html("<script>\n" + js + "\n</script>", unsafe_allow_javascript=True)


def _css_string_literal(value: str) -> str:
    """Quote a CSS string for use in ``content: var(...)`` / custom properties."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\A ")
    return f'"{escaped}"'
