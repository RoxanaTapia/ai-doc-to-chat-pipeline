"""Browser checks for client ask-pending busy (Playwright).

Runs against an unpatched Streamlit install so #207 does not depend on the
first-load index patch. Covers busy visibility in the status row,
refusal/answer/chip flows, empty Enter/click, right-click, failsafe via a
real submit, and escaped HTML.
"""

from __future__ import annotations

import atexit
import hashlib
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
import streamlit as st
from paths import repo_root

PROJECT_ROOT = repo_root()
SRC_DIR = PROJECT_ROOT / "src"
DEMO_DIR = PROJECT_ROOT / "apps" / "demo"
APP_PATH = DEMO_DIR / "app.py"

TERM_QUESTION = "How long does this agreement last?"
FEE_QUESTION = "What is the penalty fee if Beta Labs breaks this agreement?"
LAW_QUESTION = "Which country's law applies, and where are disputes settled?"
TERM_CHIP = "Which law applies?"
READY_HINT = "Ask about this document"

STUB_ENV = {
    "USE_STUB_EMBEDDINGS": "1",
    "DEMO_STUB_LLM": "1",
    "USE_DUMMY_GENERATOR": "1",
    "TOKENIZERS_PARALLELISM": "false",
}

_SERVERS: dict[tuple, tuple[subprocess.Popen, str]] = {}
_PLAYWRIGHT = None
_BROWSER = None


def ensure_streamlit_unpatched() -> None:
    """Strip any leftover first-load patch so #207 is proven on a stock install."""
    index = Path(st.__file__).resolve().parent / "static" / "index.html"
    kit = index.parent / "demo-kit"
    if kit.exists():
        shutil.rmtree(kit)
    original = index.read_text(encoding="utf-8")
    text = re.sub(
        r"<!-- ai-doc-boot -->.*?<!-- /ai-doc-boot -->\s*",
        "",
        original,
        flags=re.DOTALL,
    )
    if text != original:
        index.write_text(text, encoding="utf-8")
    if "ai-doc-boot" in text:
        text = re.sub(
            r"<!-- ai-doc-boot -->\s*<style>.*?</style>\s*",
            "",
            text,
            count=1,
            flags=re.DOTALL,
        )
        text = re.sub(
            r"<!-- ai-doc-boot -->\s*<div id=\"app-boot\".*?</script>\s*",
            "",
            text,
            count=1,
            flags=re.DOTALL,
        )
        # Legacy external-script shape from an earlier PR revision.
        text = re.sub(
            r"<!-- ai-doc-boot -->\s*<script src=\"\./ai-doc-boot\.js\"></script>\s*",
            "",
            text,
            count=1,
        )
        index.write_text(text, encoding="utf-8")
        js_path = index.parent / "ai-doc-boot.js"
        if js_path.exists():
            js_path.unlink()
    text = index.read_text(encoding="utf-8")
    assert "ai-doc-boot" not in text
    assert "app-ask-pending" not in text
    assert not (index.parent / "ai-doc-boot.js").exists()


def import_playwright():
    try:
        from playwright.sync_api import expect, sync_playwright
    except ImportError as exc:
        pytest.skip(f"Playwright not installed: {exc}")
    return sync_playwright, expect


def _install_token() -> str:
    """Fingerprint the Streamlit install the next server will load."""
    static = Path(st.__file__).resolve().parent / "static"
    digest = hashlib.sha256((static / "index.html").read_bytes()).hexdigest()[:16]
    kit = "kit" if (static / "demo-kit").exists() else "stock"
    return f"{digest}:{kit}"


def _stop_process(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        proc.terminate()
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            proc.kill()


def stop_servers() -> None:
    """Stop every Streamlit process started for the browser checks."""
    while _SERVERS:
        _key, (proc, _url) = _SERVERS.popitem()
        _stop_process(proc)


def stop_browser() -> None:
    """Close the shared Chromium, if a browser check started one."""
    global _PLAYWRIGHT, _BROWSER
    if _BROWSER is not None:
        _BROWSER.close()
        _BROWSER = None
    if _PLAYWRIGHT is not None:
        _PLAYWRIGHT.stop()
        _PLAYWRIGHT = None


def stop_browser_runtime() -> None:
    stop_servers()
    stop_browser()


atexit.register(stop_browser_runtime)


def shared_browser():
    """Chromium for the suite. One launch is enough for every browser check."""
    global _PLAYWRIGHT, _BROWSER
    if _BROWSER is None:
        sync_playwright, _expect = import_playwright()
        _PLAYWRIGHT = sync_playwright().start()
        _BROWSER = _PLAYWRIGHT.chromium.launch(headless=True)
    return _BROWSER


@contextmanager
def browser_page(**kwargs) -> Iterator:
    """A fresh page on the shared browser. The page closes when the test ends."""
    page = shared_browser().new_page(**kwargs)
    try:
        yield page
    finally:
        page.close()


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_http(url: str, timeout: float) -> None:
    import urllib.error
    import urllib.request

    deadline = time.time() + timeout
    last_error = "no attempt"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if 200 <= response.status < 500:
                    return
                last_error = f"status {response.status}"
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            last_error = str(exc)
    raise RuntimeError(f"Streamlit not ready at {url}: {last_error}")


def server_env(**extra: str) -> dict[str, str]:
    env = os.environ.copy()
    env.update(STUB_ENV)
    env.update(extra)
    env.pop("LLM_PROVIDER", None)
    env.pop("ANTHROPIC_API_KEY", None)
    env["PYTHONPATH"] = (
        f"{SRC_DIR}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(SRC_DIR)
    )
    return env


def _drop_stale_servers(token: str) -> None:
    stale = [key for key in _SERVERS if key[1] != token]
    for key in stale:
        proc, _url = _SERVERS.pop(key)
        _stop_process(proc)


def _start_server(**extra_env: str) -> tuple[subprocess.Popen, str]:
    port = free_port()
    env = server_env(**extra_env)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(APP_PATH),
            "--server.headless=true",
            "--server.address=127.0.0.1",
            f"--server.port={port}",
            "--browser.gatherUsageStats=false",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    url = f"http://127.0.0.1:{port}/app"
    try:
        wait_http(url, timeout=90)
    except Exception:
        _stop_process(proc)
        raise
    return proc, url


@contextmanager
def streamlit_server(**extra_env: str) -> Iterator[str]:
    """Reuse one Streamlit process per env and install fingerprint."""
    token = _install_token()
    _drop_stale_servers(token)
    key = (tuple(sorted(extra_env.items())), token)
    if key not in _SERVERS:
        _SERVERS[key] = _start_server(**extra_env)
    yield _SERVERS[key][1]


def wait_ready(page, expect, timeout_ms: int = 60000) -> None:
    """Open Your turn. Stub runs accept ``?tour=open`` so the scripted steps stay out of the way."""
    if "tour=open" not in page.url:
        base = page.url.split("?", 1)[0]
        page.goto(base + "?tour=open", wait_until="domcontentloaded")
    page.get_by_placeholder(READY_HINT).first.wait_for(state="visible", timeout=timeout_ms)
    expect(page.get_by_role("button", name="Send", exact=True)).to_be_enabled(timeout=timeout_ms)


def pending(page) -> bool:
    return page.evaluate("() => document.body.classList.contains('app-ask-pending')")


def ask_done_id(page) -> str:
    return page.evaluate(
        "() => (document.getElementById('app-ask-done') || {}).getAttribute?.('data-ask-id') || '0'"
    )


def finished_cards(page) -> int:
    return page.locator(".app-answer-bubble").count()


def busy_in_status_row(page) -> dict:
    """Whether the CSS busy line is visible inside the status row and on top."""
    return page.evaluate(
        """() => {
          const status = document.querySelector('.app-status');
          if (!status) return {ok: false, reason: 'no-status'};
          if (!document.body.classList.contains('app-ask-pending')) {
            return {ok: false, reason: 'not-pending'};
          }
          const r = status.getBoundingClientRect();
          if (r.width <= 0 || r.height <= 0) {
            return {ok: false, reason: 'zero-size', rect: [r.x, r.y, r.width, r.height]};
          }
          const before = getComputedStyle(status, '::before').content || '';
          if (!before.includes('Looking through the document')) {
            return {ok: false, reason: 'no-before', before};
          }
          const cx = r.left + Math.min(r.width / 2, 40);
          const cy = r.top + r.height / 2;
          const top = document.elementFromPoint(cx, cy);
          const onTop = !!top && (top === status || status.contains(top));
          if (!onTop) {
            return {
              ok: false,
              reason: 'covered',
              top: top && (top.tagName + (top.className ? '.' + top.className : '')),
              rect: [r.x, r.y, r.width, r.height],
            };
          }
          return {
            ok: true,
            rect: [r.x, r.y, r.width, r.height],
            before,
          };
        }"""
    )


def ask_and_wait(page, expect, question: str, *, expect_text: str, min_cards: int) -> None:
    """Type into Your turn and click Send. The answer shows up in a bubble."""
    box = page.get_by_placeholder(READY_HINT).first
    send = page.get_by_role("button", name="Send", exact=True)
    box.click()
    box.fill(question)
    expect(send).to_be_enabled()
    before = finished_cards(page)
    send.click()
    page.wait_for_function(
        """([before, minCards, expectText]) => {
          if (document.querySelector('.app-typing')) return false;
          const cards = document.querySelectorAll('.app-answer-bubble');
          if (cards.length < Math.max(minCards, before + 1)) return false;
          return (document.body.innerText || '').includes(expectText);
        }""",
        arg=[before, min_cards, expect_text],
        timeout=60000,
    )


SIM_HTML = """<!DOCTYPE html>
<html><body>
  <div class="stElementContainer"><div class="app-status">Ready line</div></div>
  <div id="app-ask-done" data-ask-id="1" hidden></div>
  <div class="st-key-answer_card_1">Earlier answer</div>
  <div class="st-key-ask_submit"><button type="button">Ask</button></div>
  <div data-testid="stTextInput"><input type="text" /></div>
</body></html>
"""


def raf_settle(page) -> None:
    page.evaluate(
        """() => new Promise((resolve) => {
          requestAnimationFrame(() => requestAnimationFrame(resolve));
        })"""
    )


def open_pending_sim():
    page = shared_browser().new_page()
    page.set_content(SIM_HTML)
    from tour.style import ask_pending_source

    page.evaluate("() => { window.__APP_ASK_TEST_HOOKS = true; }")
    page.add_script_tag(content=ask_pending_source())
    page.wait_for_function("() => window.__appAskPending && window.__appAskBootBound")
    return page


def cap_question(n: int) -> str:
    token = f"slot-{n:02d}"
    if n % 8 == 0:
        return f"What is the penalty fee for {token}?"
    return f"How long does {token} last?"
