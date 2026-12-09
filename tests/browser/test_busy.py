"""Browser checks for the ask-pending busy line."""

from __future__ import annotations

import browser_drive as drive
from browser_drive import (
    FEE_QUESTION,
    LAW_QUESTION,
    READY_HINT,
    TERM_CHIP,
    TERM_QUESTION,
)


def test_busy_line_appears_on_ask_when_streamlit_is_unpatched() -> None:
    """Fresh Streamlit install (no index patch): click still sets app-ask-pending."""
    drive.ensure_streamlit_unpatched()
    sync_playwright, expect = drive.import_playwright()
    with drive.streamlit_server(DEMO_STUB_STREAM_DELAY_MS="80") as url:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1100, "height": 900})
            page.goto(url, wait_until="domcontentloaded")
            drive.wait_ready(page, expect)
            # Client boot arrived via st.html, not /ai-doc-boot.js.
            assert page.evaluate("() => !!window.__appAskBootBound") is True
            drive.ask_and_wait(page, expect, TERM_QUESTION, expect_text="Three years.", min_cards=1)

            box = page.get_by_placeholder(READY_HINT).first
            ask = page.get_by_role("button", name="Ask", exact=True)
            box.fill(LAW_QUESTION)
            expect(ask).to_be_enabled()
            ask.click()
            page.wait_for_function(
                "() => document.body.classList.contains('app-ask-pending')",
                timeout=100,
            )
            info = drive.busy_in_status_row(page)
            assert info.get("ok"), info
            page.wait_for_function(
                "() => !document.body.classList.contains('app-ask-pending')",
                timeout=60000,
            )
            browser.close()
    drive.ensure_streamlit_unpatched()


def test_busy_line_visible_in_status_row_within_100ms() -> None:
    drive.ensure_streamlit_unpatched()
    sync_playwright, expect = drive.import_playwright()
    with drive.streamlit_server(DEMO_STUB_STREAM_DELAY_MS="80") as url:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1100, "height": 900})
            page.goto(url, wait_until="domcontentloaded")
            drive.wait_ready(page, expect)
            drive.ask_and_wait(page, expect, TERM_QUESTION, expect_text="Three years.", min_cards=1)

            box = page.get_by_placeholder(READY_HINT).first
            ask = page.get_by_role("button", name="Ask", exact=True)
            box.fill(LAW_QUESTION)
            expect(ask).to_be_enabled()
            ask.click()
            page.wait_for_function(
                """() => {
                  if (!document.body.classList.contains('app-ask-pending')) return false;
                  const status = document.querySelector('.app-status');
                  if (!status) return false;
                  const r = status.getBoundingClientRect();
                  if (r.width <= 0 || r.height <= 0) return false;
                  const before = getComputedStyle(status, '::before').content || '';
                  if (!before.includes('Looking through the document')) return false;
                  const cx = r.left + Math.min(r.width / 2, 40);
                  const cy = r.top + r.height / 2;
                  const top = document.elementFromPoint(cx, cy);
                  return !!top && (top === status || status.contains(top));
                }""",
                timeout=100,
            )
            info = drive.busy_in_status_row(page)
            assert info.get("ok"), info
            assert info["rect"][2] > 0 and info["rect"][3] > 0
            # Stale rerun fade is opacity 1s ease-in with a 0.5s delay. Override it.
            fade = page.evaluate(
                """() => {
                  const el = document.querySelector('.stElementContainer:has(.app-status)');
                  if (!el) return null;
                  const cs = getComputedStyle(el);
                  return {
                    opacity: cs.opacity,
                    duration: cs.transitionDuration,
                    delay: cs.transitionDelay,
                  };
                }"""
            )
            assert fade == {"opacity": "1", "duration": "0s", "delay": "0s"}, fade
            # Status row sits below the hero, not at the page origin.
            assert info["rect"][1] > 40
            page.wait_for_function(
                "() => !document.body.classList.contains('app-ask-pending')",
                timeout=60000,
            )
            browser.close()


def test_answer_then_refusal_clears_pending() -> None:
    sync_playwright, expect = drive.import_playwright()
    with drive.streamlit_server() as url:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1100, "height": 1400})
            page.goto(url, wait_until="domcontentloaded")
            drive.wait_ready(page, expect)
            drive.ask_and_wait(page, expect, TERM_QUESTION, expect_text="Three years.", min_cards=1)
            assert not drive.pending(page)
            assert drive.finished_cards(page) >= 1

            drive.ask_and_wait(
                page,
                expect,
                FEE_QUESTION,
                expect_text="doesn't cover that",
                min_cards=2,
            )
            assert not drive.pending(page)
            assert drive.finished_cards(page) >= 2
            browser.close()


def test_refusal_then_answer_clears_pending() -> None:
    sync_playwright, expect = drive.import_playwright()
    with drive.streamlit_server() as url:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1100, "height": 1400})
            page.goto(url, wait_until="domcontentloaded")
            drive.wait_ready(page, expect)
            drive.ask_and_wait(
                page,
                expect,
                FEE_QUESTION,
                expect_text="doesn't cover that",
                min_cards=1,
            )
            drive.ask_and_wait(page, expect, LAW_QUESTION, expect_text="Spain", min_cards=2)
            assert not drive.pending(page)
            assert "Spain" in page.locator("body").inner_text()
            browser.close()


def test_chip_click_marks_pending_and_answers() -> None:
    sync_playwright, expect = drive.import_playwright()
    with drive.streamlit_server(DEMO_STUB_STREAM_DELAY_MS="60") as url:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1100, "height": 1400})
            page.goto(url, wait_until="domcontentloaded")
            drive.wait_ready(page, expect)
            chip = page.get_by_role("button", name=TERM_CHIP, exact=True)
            expect(chip).to_be_visible(timeout=30000)
            chip.click()
            page.wait_for_function(
                """() => {
                  if (!document.body.classList.contains('app-ask-pending')) return false;
                  const status = document.querySelector('.app-status');
                  if (!status) return false;
                  const before = getComputedStyle(status, '::before').content || '';
                  return before.includes('Looking through the document');
                }""",
                timeout=100,
            )
            page.wait_for_function(
                """() => {
                  if (document.body.classList.contains('app-ask-pending')) return false;
                  return (document.body.innerText || '').includes('Three years.');
                }""",
                timeout=60000,
            )
            assert not drive.pending(page)
            assert drive.finished_cards(page) >= 1
            browser.close()


def test_failsafe_timer_restores_page_via_real_submit() -> None:
    """Failsafe arms on a real Ask click; fires before a slow answer can clear it."""
    sync_playwright, expect = drive.import_playwright()
    # Slow stub so ask-done cannot bump before the short failsafe fires.
    with drive.streamlit_server(DEMO_STUB_STREAM_DELAY_MS="250") as url:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1100, "height": 900})
            page.add_init_script(
                "window.__APP_ASK_TEST_HOOKS = true; window.__APP_ASK_FAILSAFE_MS = 700;"
            )
            page.goto(url, wait_until="domcontentloaded")
            drive.wait_ready(page, expect)
            drive.ask_and_wait(page, expect, TERM_QUESTION, expect_text="Three years.", min_cards=1)
            cards_before = drive.finished_cards(page)

            box = page.get_by_placeholder(READY_HINT).first
            box.fill(LAW_QUESTION)
            page.get_by_role("button", name="Ask", exact=True).click()
            page.wait_for_function(
                "() => document.body.classList.contains('app-ask-pending')",
                timeout=5000,
            )
            assert drive.busy_in_status_row(page).get("ok")
            page.wait_for_function(
                "() => !document.body.classList.contains('app-ask-pending')",
                timeout=5000,
            )
            assert not drive.pending(page)
            # Client busy CSS is gone; Streamlit may already have cleared the slot
            # for the in-flight ask, so do not require prior cards to still exist.
            assert not drive.busy_in_status_row(page).get("ok")
            before_css = page.evaluate(
                "() => getComputedStyle(document.querySelector('.app-status'), '::before').content"
            )
            assert "Looking through the document" not in (before_css or "")
            assert cards_before >= 1
            browser.close()


def test_html_in_answer_is_escaped() -> None:
    sync_playwright, expect = drive.import_playwright()
    with drive.streamlit_server(DEMO_STUB_HTML_ANSWER="1") as url:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1100, "height": 1400})
            page.goto(url, wait_until="domcontentloaded")
            drive.wait_ready(page, expect)
            drive.ask_and_wait(
                page,
                expect,
                LAW_QUESTION,
                expect_text="payload about Spain",
                min_cards=1,
            )
            assert (
                page.locator(
                    ".app-answer-headline script, [class*='st-key-answer_card_'] script"
                ).count()
                == 0
            )
            assert page.locator("[class*='st-key-answer_card_'] img[src='x']").count() == 0
            body = page.locator("body").inner_text()
            assert "<script>" in body or "alert(1)" in body
            assert "payload about Spain" in body
            browser.close()


def test_typed_enter_on_first_refusal_shows_busy_line() -> None:
    """A typed Enter on a refusal, as the first question, sets the busy line."""
    sync_playwright, expect = drive.import_playwright()
    with drive.streamlit_server(DEMO_STUB_STREAM_DELAY_MS="120") as url:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1100, "height": 900})
            page.goto(url, wait_until="domcontentloaded")
            drive.wait_ready(page, expect)
            box = page.get_by_placeholder(READY_HINT).first
            box.click()
            box.type(FEE_QUESTION, delay=0)
            box.press("Enter")
            page.wait_for_function(
                "() => document.body.classList.contains('app-ask-pending')",
                timeout=100,
            )
            info = drive.busy_in_status_row(page)
            assert info.get("ok"), info
            page.wait_for_function(
                """() => {
                  if (document.body.classList.contains('app-ask-pending')) return false;
                  const text = document.body.innerText || '';
                  return text.includes("doesn't cover that");
                }""",
                timeout=60000,
            )
            assert not drive.pending(page)
            assert drive.finished_cards(page) >= 1
            browser.close()
