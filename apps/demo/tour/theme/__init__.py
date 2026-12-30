"""Tour, theme: load the demo CSS and the ask-pending client into the page.

Kit tokens, light and dark, keyed on data-theme. The boot patch sets that
attribute before first paint. Ask-pending CSS lives in the theme files and
loads with them. Busy copy is supplied at inject time via ``--app-doc-answering``.

The stylesheet, the client script, and the hero image are static files. The
page only receives the short links, so a rerun does not send them again.
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

_THEME_DIR = Path(__file__).resolve().parent
_DEMO_DIR = _THEME_DIR.parents[1]
_STATIC_DIR = _DEMO_DIR / "static"
# One stylesheet, split by area. Order is the cascade: later files win.
_THEME_PARTS = ("tokens.css", "layout.css", "story.css", "chat.css", "lets-talk.css", "chrome.css")
_THEME_CSS = "\n".join((_THEME_DIR / name).read_text(encoding="utf-8") for name in _THEME_PARTS)
# One client script. The parts share one closure and stay in this order.
_JS_PARTS = ("busy.js", "viewer.js", "form.js", "scroll.js", "pulses.js", "footer.js")


def ask_pending_source() -> str:
    """The ask-pending client, joined from the part files."""
    client = _THEME_DIR / "client"
    return "".join((client / name).read_text(encoding="utf-8") for name in _JS_PARTS)


_HIDE_SIDEBAR_CSS = (_THEME_DIR / "hide_sidebar.css").read_text(encoding="utf-8")
# baseUrlPath is "app", and Streamlit serves ./static under /app/static.
STATIC_URL = "/app/app/static/"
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
    (_STATIC_DIR / "ask_pending.js").write_text(ask_pending_source(), encoding="utf-8")
    _published = True


def inject_theme(*, hide_sidebar: bool = True, busy_label: str | None = None) -> None:
    """Point the page at the static theme. The busy label stays a tiny inline rule.

    ``busy_label`` sets ``--app-doc-answering`` from tour.copy.page_copy so the CSS busy
    line stays in sync with the server status string. The font, the stylesheet, and
    the client script are attached to ``document.head`` once, so a rerun does not
    swap them out and repaint the page.
    """
    _publish_static()
    label = busy_label if busy_label else "Looking through the document"
    root = f":root {{ --app-doc-answering: {_css_string_literal(label)}; }}"
    hide = _HIDE_SIDEBAR_CSS if hide_sidebar else ""
    inject_ask_pending_client(root_css=root, hide_css=hide)


def inject_ask_pending_client(*, root_css: str = "", hide_css: str = "") -> None:
    """Load the font, the theme, and ask-pending JS once per page (no index patch)."""
    _publish_static()
    payload = json.dumps(
        {
            "font": _FONT,
            "theme": f"{STATIC_URL}demo-theme.css",
            "js": f"{STATIC_URL}ask_pending.js",
            "root": root_css,
            "hide": hide_css,
        }
    )
    # No raw "<" in the script. DOMPurify drops an inlined script that contains one.
    st.html(
        "<script>"
        "(function () {"
        f"var cfg = {payload};"
        "var head = document.head;"
        "function link(id, rel, href, cross) {"
        "if (document.getElementById(id)) return;"
        'var el = document.createElement("link");'
        "el.id = id; el.rel = rel; el.href = href;"
        'if (cross) el.crossOrigin = "anonymous";'
        "head.appendChild(el);"
        "}"
        'link("demo-pre-g", "preconnect", "https://fonts.googleapis.com", false);'
        'link("demo-pre-s", "preconnect", "https://fonts.gstatic.com", true);'
        'link("demo-font", "stylesheet", cfg.font, false);'
        'link("demo-theme", "stylesheet", cfg.theme, false);'
        'if (!document.getElementById("demo-ask-js")) {'
        'var script = document.createElement("script");'
        'script.id = "demo-ask-js"; script.src = cfg.js;'
        "head.appendChild(script);"
        "}"
        'var style = document.getElementById("demo-root-vars");'
        "if (!style) {"
        'style = document.createElement("style");'
        'style.id = "demo-root-vars";'
        "head.appendChild(style);"
        "}"
        "style.textContent = cfg.root + cfg.hide;"
        "})();"
        "</script>",
        unsafe_allow_javascript=True,
    )


def _css_string_literal(value: str) -> str:
    """Quote a CSS string for use in ``content: var(...)`` / custom properties."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\A ")
    return f'"{escaped}"'
