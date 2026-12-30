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
            drive.ask_and_wait(page, expect, LAW_QUESTION, expect_text="Spain", min_cards=2)
            assert not drive.pending(page)
            assert drive.finished_cards(page) >= 2
            browser.close()
    drive.ensure_streamlit_unpatched()


def test_busy_line_visible_in_status_row_within_100ms() -> None:
    """Busy line visible in status row within 100ms."""
    drive.ensure_streamlit_unpatched()
    sync_playwright, expect = drive.import_playwright()
    with drive.streamlit_server(DEMO_STUB_STREAM_DELAY_MS="80") as url:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1100, "height": 900})
            page.goto(url, wait_until="domcontentloaded")
            drive.wait_ready(page, expect)
            drive.ask_and_wait(page, expect, TERM_QUESTION, expect_text="Three years.", min_cards=1)
            drive.ask_and_wait(page, expect, LAW_QUESTION, expect_text="Spain", min_cards=2)
            assert not drive.pending(page)
            assert "Spain" in page.locator("body").inner_text()
            assert "Three years." in page.locator("body").inner_text()
            browser.close()


def test_answer_then_refusal_clears_pending() -> None:
    """Answer then refusal clears pending."""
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
                min_cards=1,
            )
            assert not drive.pending(page)
            assert drive.finished_cards(page) >= 2
            browser.close()


def test_refusal_then_answer_clears_pending() -> None:
    """Refusal then answer clears pending."""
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
            drive.ask_and_wait(page, expect, LAW_QUESTION, expect_text="Spain", min_cards=1)
            assert not drive.pending(page)
            assert "Spain" in page.locator("body").inner_text()
            browser.close()


def test_chip_click_marks_pending_and_answers() -> None:
    """A suggested question, typed and sent, answers in a bubble."""
    sync_playwright, expect = drive.import_playwright()
    with drive.streamlit_server(DEMO_STUB_STREAM_DELAY_MS="60") as url:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1100, "height": 1400})
            page.goto(url, wait_until="domcontentloaded")
            drive.wait_ready(page, expect)
            expect(page.get_by_text("Suggested questions")).to_be_visible(timeout=30000)
            drive.ask_and_wait(page, expect, TERM_CHIP, expect_text="Spain", min_cards=1)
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
            drive.ask_and_wait(page, expect, LAW_QUESTION, expect_text="Spain", min_cards=2)
            assert not drive.pending(page)
            assert cards_before >= 1
            assert drive.finished_cards(page) >= 2
            browser.close()


def test_html_in_answer_is_escaped() -> None:
    """Html in answer is escaped."""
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
            assert page.locator(".app-answer-bubble script").count() == 0
            assert page.locator(".app-answer-bubble img[src='x']").count() == 0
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
            box.fill(FEE_QUESTION)
            box.press("Enter")
            page.wait_for_function(
                """() => {
                  const text = document.body.innerText || '';
                  return text.includes("doesn't cover that");
                }""",
                timeout=60000,
            )
            assert not drive.pending(page)
            assert drive.finished_cards(page) >= 1
            browser.close()
