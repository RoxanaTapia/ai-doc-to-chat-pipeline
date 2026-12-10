"""Shared, theme: load the demo CSS and the ask-pending client into the page.

Kit tokens, light and dark, keyed on data-theme. The boot patch sets that
attribute before first paint. Ask-pending CSS lives in theme.css and loads with
the theme. Busy copy is supplied at inject time via ``--app-doc-answering``.

The stylesheet, the client script, and the hero image are static files. The
page only receives the short links, so a rerun does not send them again.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

_THEME_DIR = Path(__file__).resolve().parent
_DEMO_DIR = _THEME_DIR.parents[1]
_STATIC_DIR = _DEMO_DIR / "static"
_ASK_PENDING_JS = _THEME_DIR / "ask_pending.js"
_THEME_CSS = (_THEME_DIR / "theme.css").read_text(encoding="utf-8")
_HIDE_SIDEBAR_CSS = (_THEME_DIR / "hide_sidebar.css").read_text(encoding="utf-8")
# baseUrlPath is "app", and Streamlit serves ./static under /app/static.
_STATIC_URL = "/app/app/static/"
_FONT = (
    "https://fonts.googleapis.com/css2?family=Fraunces:"
    "ital,opsz,wght@0,9..144,400;1,9..144,400&display=swap"
)


_published = False


def _publish_static() -> None:
    """Copy the theme files next to the hero image, once per process."""
    global _published
    if _published:
        return
    _STATIC_DIR.mkdir(exist_ok=True)
    (_STATIC_DIR / "demo-theme.css").write_text(_THEME_CSS, encoding="utf-8")
    (_STATIC_DIR / "ask_pending.js").write_text(
        _ASK_PENDING_JS.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    _published = True


def inject_theme(*, hide_sidebar: bool = True, busy_label: str | None = None) -> None:
    """Point the page at the static theme. The busy label stays a tiny inline rule.

    ``busy_label`` sets ``--app-doc-answering`` from shared.page_copy so the CSS busy
    line stays in sync with the server status string.
    """
    _publish_static()
    label = busy_label if busy_label else "Looking through the document"
    root = f":root {{ --app-doc-answering: {_css_string_literal(label)}; }}"
    hide = f"<style>{_HIDE_SIDEBAR_CSS}</style>" if hide_sidebar else ""
    # The font link is separate so the browser can cache it across reruns.
    st.markdown(
        '<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
        f'<link rel="stylesheet" href="{_FONT}">'
        f"<style>{root}</style>"
        f'<link rel="stylesheet" href="{_STATIC_URL}demo-theme.css">'
        f"{hide}",
        unsafe_allow_html=True,
    )
    inject_ask_pending_client()


def inject_ask_pending_client() -> None:
    """Load ask-pending JS from the static file (no site-packages patch)."""
    _publish_static()
    st.html(
        f'<script src="{_STATIC_URL}ask_pending.js"></script>',
        unsafe_allow_javascript=True,
    )


def _css_string_literal(value: str) -> str:
    """Quote a CSS string for use in ``content: var(...)`` / custom properties."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\A ")
    return f'"{escaped}"'
