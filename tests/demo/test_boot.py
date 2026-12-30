"""Unit tests for the Streamlit index.html first-paint boot patch."""

from __future__ import annotations

from pathlib import Path

from paths import load_deploy, repo_root

PROJECT_ROOT = repo_root()
DEPLOY_DIR = PROJECT_ROOT / "deploy"

_patch = load_deploy("first_paint/patch_index")
_ops = load_deploy("operator_mark/operator_mark")
MARKER = _patch.MARKER
patch = _patch.patch


def test_boot_script_is_injected_once(tmp_path: Path) -> None:
    index = tmp_path / "index.html"
    index.write_text(
        "<!DOCTYPE html><html><head><title>t</title></head><body></body></html>",
        encoding="utf-8",
    )
    css = "[data-testid='stSkeleton'] { opacity: 0 !important; }"
    js = "document.getElementById('app-boot');"
    assert patch(index, css, js) is True
    text = index.read_text(encoding="utf-8")
    assert MARKER in text
    assert 'id="app-boot"' in text
    assert "Reading the contract" in text
    assert "app-boot__dots" in text
    assert css in text
    assert js in text
    assert text.index("</style>") < text.index("</head>")
    assert text.index("app-boot") < text.index("</body>")
    assert 'src="/app/demo-kit/theme-init.js"' in text
    assert 'href="/app/app/static/brand/favicon.png"' in text
    assert 'href="/app/app/static/brand/apple-touch-icon.png"' in text
    assert 'src="/app/app/static/brand/mark.png"' in text
    assert "plus-jakarta-sans-latin.woff2" in text
    assert "bricolage-grotesque-latin.woff2" not in text
    assert 'content="#FDF8F7"' in text
    assert 'href="/app/demo-kit/demo-kit.css"' in text
    assert 'class="dk-header"' in text
    assert "Ask your document" in text
    assert "Portfolio demo · fictional business · sample data" not in text
    assert "Back to portfolio" in text
    assert "Log out" in text
    assert 'id="demo-exit"' in text
    assert 'href="https://roxanatapia.dev/"' in text
    assert "/invite/exit" not in text
    assert "Exit demo" not in text
    before, after = text.split('id="demo-exit"', 1)
    exit_tag = before[before.rfind("<a") :] + 'id="demo-exit"' + after[: after.find(">") + 1]
    assert 'href="https://roxanatapia.dev/"' in exit_tag
    assert "target=" not in exit_tag
    assert "btn-primary" not in exit_tag
    assert 'src="/app/demo-kit/theme.js"' in text
    assert 'src="/app/demo-kit/motion.js"' in text
    assert "ops-heartbeat.js" not in text
    assert text.index("theme-init.js") < text.index("</style>")
    assert patch(index, css, js) is False


def test_boot_js_fail_safes_and_slow_copy() -> None:
    """Overlay must not cover exceptions forever; cold starts keep a longer loader."""
    js = (DEPLOY_DIR / "first_paint" / "boot.js").read_text(encoding="utf-8")
    assert 'BOOT_TEXT = "Reading the contract"' in js
    assert 'SLOW_TEXT = "Still starting up…"' in js
    assert "SLOW_MS = 8000" in js
    assert "FAILSAFE_MS = 30000" in js
    assert 'data-testid="stException"' in js
    assert 'data-testid="stAlert"' in js
    assert "hasErrorSurface" in js
    assert "elapsed >= FAILSAFE_MS" in js
    assert "elapsed >= SLOW_MS" in js
    assert "connection error" in js
    # Ready path still requires the ask shell; fail-safes are extra dismisses.
    assert "stTextInput" in js
    assert "dismiss()" in js


def test_boot_js_dismiss_gate_waits_for_theme_fonts_and_frame() -> None:
    """Shell ready is not enough: hold until theme CSS applies, fonts settle, one frame."""
    js = (DEPLOY_DIR / "first_paint" / "boot.js").read_text(encoding="utf-8")
    css = (DEPLOY_DIR / "first_paint" / "boot.css").read_text(encoding="utf-8")
    patcher = (DEPLOY_DIR / "first_paint" / "patch_index.py").read_text(encoding="utf-8")

    assert "THEME_GATE_MS = 4000" in js
    assert "themeApplied" in js
    assert '"--app-bg"' in js
    assert "settleThemeThenDismiss" in js
    assert "document.fonts" in js
    assert "fonts.ready" in js
    assert "requestAnimationFrame(() => dismiss())" in js
    # Ready path goes through the settle gate; errors / failsafe still dismiss now.
    assert "settleThemeThenDismiss()" in js
    ready_block = js.split("if (ready())", 1)[1].split("window.requestAnimationFrame(tick)", 1)[0]
    assert "settleThemeThenDismiss()" in ready_block
    assert "dismiss()" not in ready_block.replace("settleThemeThenDismiss()", "")

    assert "app-boot__dots" in css
    assert "prefers-reduced-motion" in css
    assert "app-boot-dots" in css
    assert "animation: none" in css
    assert "#101E40" in css
    assert "#FDF8F7" in css
    assert "#FBF5F2" in css
    assert "#0E1629" in css
    assert "#C23E4B" not in css
    assert "#0E1A24" not in css
    assert "prefers-color-scheme: dark" in css
    assert 'class="app-boot__dots"' in patcher
    assert 'class="app-boot__label"' in patcher
    assert "theme-init.js" in patcher
    assert "install_server_hook" in patcher
    assert "starlette_static_routes.py" in patcher
    assert "wrap_static_handler" in patcher
    ops = (DEPLOY_DIR / "operator_mark" / "operator_mark.py").read_text(encoding="utf-8")
    assert 'OPS_HEADER = "X-Ops-Ok"' in ops
    assert "ops-heartbeat.js" in ops
    assert 'data-operator="true"' in ops


def test_operator_header_adds_flag_and_heartbeat() -> None:
    transform_index = _ops.transform_index

    raw = b'<!DOCTYPE html><html lang="en"><body><p>Hi</p></body></html>'
    visitor = transform_index(raw, operator=False)
    assert visitor == raw
    operator = transform_index(raw, operator=True).decode("utf-8")
    assert '<html data-operator="true"' in operator
    assert 'src="/app/demo-kit/ops-heartbeat.js"' in operator
    again = transform_index(operator.encode("utf-8"), operator=True).decode("utf-8")
    assert again.count("data-operator=") == 1
    assert again.count("ops-heartbeat.js") == 1


def _response_bytes(response: object) -> bytes:
    """Bytes a static response will send. File responses still point at the file."""
    path = getattr(response, "path", None)
    if isinstance(path, (str, Path)):
        return Path(path).read_bytes()
    body = getattr(response, "body", b"")
    return bytes(body)


def test_ops_hook_rewrites_only_operator_index(tmp_path: Path) -> None:
    """The static handler keeps visitors unchanged and rewrites an operator index."""
    import asyncio

    wrap_static_handler = _ops.wrap_static_handler
    from streamlit.web.server.starlette.starlette_static_routes import (
        create_streamlit_static_handler,
    )

    page = tmp_path / "index.html"
    page.write_text("<html><body>Hi</body></html>", encoding="utf-8")
    plain = tmp_path / "plain.txt"
    plain.write_bytes(b"plain")

    handler = wrap_static_handler(create_streamlit_static_handler)(str(tmp_path), None)

    def _scope(path: str, headers: dict[str, str]) -> dict:
        return {
            "type": "http",
            "method": "GET",
            "path": path,
            "headers": [(key.lower().encode(), value.encode()) for key, value in headers.items()],
            "query_string": b"",
        }

    async def _get(path: str, headers: dict[str, str]) -> object:
        relative = path.lstrip("/")
        return await handler.get_response(relative, _scope(path, headers))

    async def _check() -> None:
        visitor = await _get("/", {})
        operator = await _get("/", {"X-Ops-Ok": "1"})
        asset = await _get("/plain.txt", {"X-Ops-Ok": "1"})
        visitor_body = _response_bytes(visitor)
        operator_body = _response_bytes(operator)
        assert b"data-operator" not in visitor_body
        assert b"ops-heartbeat.js" not in visitor_body
        assert visitor_body == page.read_bytes()
        assert b'data-operator="true"' in operator_body
        assert b"/app/demo-kit/ops-heartbeat.js" in operator_body
        assert operator.headers["content-length"] == str(len(operator_body))
        assert operator.headers["etag"] != visitor.headers.get("etag")
        assert operator.headers["etag"].endswith('-ops"')
        assert _response_bytes(asset) == b"plain"

    asyncio.run(_check())


def test_unsaved_theme_defaults_to_light() -> None:
    """No saved choice is light. A saved auto still follows the device."""
    init = (PROJECT_ROOT / "vendor" / "demo-kit" / "theme-init.js").read_text(encoding="utf-8")
    menu = (PROJECT_ROOT / "vendor" / "demo-kit" / "theme.js").read_text(encoding="utf-8")
    boot = (DEPLOY_DIR / "first_paint" / "boot.js").read_text(encoding="utf-8")

    assert "Default is light" in init
    assert '? stored : "light"' in init
    assert '? stored : "auto"' not in init
    assert "(prefers-color-scheme: dark)" in init
    assert 'fromCookie === "auto"' in init
    assert 'return "light";' in menu
    assert 'return "auto";' not in menu

    # The sun/pill/moon control uses the same keys and does not rewrite auto.
    assert 'var COOKIE = "rt_theme"' in boot
    assert 'var STORAGE = "theme"' in boot
    assert "function readCookie" in boot
    assert "localStorage.getItem(STORAGE)" in boot
    assert 'if (choice === "auto")' in boot
    assert "localStorage.setItem(STORAGE, picked)" in boot


def test_vendored_demo_kit_matches_sums() -> None:
    import subprocess

    script = PROJECT_ROOT / "vendor" / "demo-kit" / "check-hash.sh"
    completed = subprocess.run(["sh", str(script)], check=False, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    version = (PROJECT_ROOT / "vendor" / "demo-kit" / "VERSION").read_text(encoding="utf-8")
    assert version == "3\n"
    kit_css = (PROJECT_ROOT / "vendor" / "demo-kit" / "demo-kit.css").read_text(encoding="utf-8")
    motion = (PROJECT_ROOT / "vendor" / "demo-kit" / "motion.js").read_text(encoding="utf-8")
    assert "prefers-reduced-motion" in kit_css
    assert "reducedMotion" in motion or "prefers-reduced-motion" in motion
    assert "fonts.googleapis.com" not in kit_css
