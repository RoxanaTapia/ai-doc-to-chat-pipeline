#!/usr/bin/env python3
"""Patch Streamlit's index so first paint already has the brand shell and boot loader.

Story: Streamlit's stock index paints a blank shell, then Python CSS arrives.
This file writes the kit, the brand header, and the boot overlay into that index
before the server starts.
Steps: copy the kit, insert the markup once, then install the operator mark hook.
Downstream: the Dockerfile runs this. Tests load it by path.
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

MARKER = "<!-- ai-doc-boot -->"
END_MARKER = "<!-- /ai-doc-boot -->"
KIT_URL_PREFIX = "/app/demo-kit"
HOOK_MARKER = "# ai-doc-ops-hook"
OPS_MODULE = "operator_mark.py"
_SHORTCUT_ICON = re.compile(
    r"[ \t]*<link rel=\"shortcut icon\" href=\"\./favicon\.png\"\s*/>\s*",
)


def _repo_root() -> Path:
    """Directory that contains vendor/demo-kit, two levels above this file."""
    return Path(__file__).resolve().parents[2]


def _index_path() -> Path:
    import streamlit

    return Path(streamlit.__file__).resolve().parent / "static" / "index.html"


def _kit_dir() -> Path:
    return _repo_root() / "vendor" / "demo-kit"


def _header_html() -> str:
    raw = (Path(__file__).resolve().parent / "brand_header.html").read_text(encoding="utf-8")
    return raw.strip()


def _copy_kit(index: Path) -> None:
    """Serve the vendored kit next to Streamlit's index, same origin."""
    src = _kit_dir()
    if not src.is_dir():
        return
    dest = index.parent / "demo-kit"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)


def _brand_early(prefix: str) -> str:
    # Blocking script: data-theme is set before the rest of <head> is fetched.
    return f'{MARKER}\n<script src="{prefix}/theme-init.js"></script>\n{END_MARKER}\n'


def _brand_head(prefix: str, css: str) -> str:
    return (
        f"{MARKER}\n"
        '<meta name="theme-color" content="#FDF8F7" />\n'
        '<link rel="icon" href="/app/app/static/brand/favicon.png" '
        'type="image/png" sizes="32x32" />\n'
        '<link rel="apple-touch-icon" href="/app/app/static/brand/apple-touch-icon.png" />\n'
        f'<link rel="preload" href="{prefix}/fonts/plus-jakarta-sans-latin.woff2" '
        'as="font" type="font/woff2" />\n'
        f'<link rel="stylesheet" href="{prefix}/demo-kit.css" />\n'
        f"<style>\n{css.rstrip()}\n</style>\n"
        f"{END_MARKER}\n"
    )


def _brand_body(prefix: str, js: str) -> str:
    header = _header_html()
    return (
        f"{MARKER}\n"
        f"{header}\n"
        f'<div id="app-boot" role="status" aria-live="polite">'
        f'<p class="app-boot__line">'
        f'<span class="app-boot__label">Reading the contract</span>'
        f'<span class="app-boot__dots" aria-hidden="true"></span>'
        f"</p>"
        f"</div>\n"
        f"<script>\n{js.rstrip()}\n</script>\n"
        f'<script src="{prefix}/theme.js"></script>\n'
        f'<script src="{prefix}/motion.js"></script>\n'
        f"{END_MARKER}\n"
    )


def patch(index: Path, css: str, js: str, *, prefix: str = KIT_URL_PREFIX) -> bool:
    """Insert boot and brand markup once. Returns True when the file changed.

    Story: a second run must leave an already patched index alone.
    Steps: copy the kit, stop if the marker is present, then write head and body.
    Downstream: main() and the first-load test call this.
    """
    # Step 1: the kit has to sit beside index.html before the tags point at it.
    _copy_kit(index)
    text = index.read_text(encoding="utf-8")
    if MARKER in text:
        return False
    if "</head>" not in text or "<body>" not in text or "<head>" not in text:
        raise SystemExit(f"unexpected Streamlit index.html shape: {index}")

    # Step 2: drop Streamlit's shortcut icon, then write the brand shell.
    text = _SHORTCUT_ICON.sub("", text)
    text = text.replace("<head>", "<head>\n" + _brand_early(prefix), 1)
    text = text.replace("</head>", _brand_head(prefix, css) + "</head>", 1)
    text = text.replace("<body>", "<body>\n" + _brand_body(prefix, js), 1)
    index.write_text(text, encoding="utf-8")
    return True


def _server_dir() -> Path:
    import streamlit

    return Path(streamlit.__file__).resolve().parent / "web" / "server"


def install_server_hook() -> bool:
    """Copy the operator rewriter beside Streamlit and call it from the static routes.

    Story
    -----
    Streamlit 1.68 serves index.html from Starlette. The edge still marks an
    operator request with X-Ops-Ok. The hook wraps the static handler so that
    request gets the operator index.

    Steps
    -----
    1. Copy operator_mark.py into Streamlit's starlette package
    2. Append the wrap call once, at the bottom of the static routes module

    Downstream
    ----------
    The image build runs this before the server starts. The first-load test
    restores the file afterwards.
    """
    # Step 1: The running server imports this copy, not the deploy/ source.
    server = _server_dir() / "starlette"
    source = Path(__file__).resolve().parents[1] / "operator_mark" / OPS_MODULE
    target = server / OPS_MODULE
    target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    # Step 2: One assignment. A second run leaves the module alone.
    routes = server / "starlette_static_routes.py"
    text = routes.read_text(encoding="utf-8")
    if HOOK_MARKER in text:
        return False
    snippet = (
        f"\n{HOOK_MARKER}\n"
        "from streamlit.web.server.starlette.operator_mark import wrap_static_handler"
        " as _ai_doc_wrap_static\n"
        "\n"
        "create_streamlit_static_handler = "
        "_ai_doc_wrap_static(create_streamlit_static_handler)\n"
    )
    routes.write_text(text + snippet, encoding="utf-8")
    return True


def main(argv: list[str] | None = None) -> int:
    """Patch the installed index, then hook the operator mark.

    Story: the image build needs both the first-paint markup and the operator hook.
    Steps: read boot CSS and JS, patch the index, install the hook, print the result.
    """
    args = list(argv if argv is not None else sys.argv[1:])
    here = Path(__file__).resolve().parent
    # Step 1: boot files live next to this script.
    css = (here / "boot.css").read_text(encoding="utf-8")
    js = (here / "boot.js").read_text(encoding="utf-8")
    target = Path(args[0]) if args else _index_path()
    # Step 2: patch once, then wrap the static handler.
    changed = patch(target, css, js)
    hooked = install_server_hook()
    print(f"{'patched' if changed else 'already-patched'}: {target}")
    print(f"{'hooked' if hooked else 'already-hooked'}: operator index")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
