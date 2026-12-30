"""Empty Enter and Ask do not mark a question pending."""

from __future__ import annotations

import browser_drive as drive
from browser_drive import (
    LAW_QUESTION,
    READY_HINT,
    TERM_QUESTION,
)


def test_empty_enter_and_empty_click_do_not_mark_pending() -> None:
    """Empty enter and empty click do not mark pending."""
    sync_playwright, expect = drive.import_playwright()
    with drive.streamlit_server() as url:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1100, "height": 900})
            page.goto(url, wait_until="domcontentloaded")
            drive.wait_ready(page, expect)
            drive.ask_and_wait(page, expect, TERM_QUESTION, expect_text="Three years.", min_cards=1)
            cards_before = drive.finished_cards(page)

            box = page.get_by_placeholder(READY_HINT).first
            box.click()
            box.fill("")
            box.press("Enter")
            page.wait_for_timeout(400)
            assert not drive.pending(page)
            assert drive.finished_cards(page) == cards_before

            page.get_by_role("button", name="Send", exact=True).click()
            page.wait_for_timeout(400)
            assert not drive.pending(page)
            assert drive.finished_cards(page) == cards_before
            browser.close()


def test_right_click_ask_does_not_mark_pending() -> None:
    """Right click ask does not mark pending."""
    sync_playwright, expect = drive.import_playwright()
    with drive.streamlit_server() as url:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1100, "height": 900})
            page.goto(url, wait_until="domcontentloaded")
            drive.wait_ready(page, expect)
            drive.ask_and_wait(page, expect, TERM_QUESTION, expect_text="Three years.", min_cards=1)

            box = page.get_by_placeholder(READY_HINT).first
            box.fill(LAW_QUESTION)
            send = page.get_by_role("button", name="Send", exact=True)
            send.click(button="right")
            page.wait_for_timeout(400)
            assert not drive.pending(page)
            browser.close()


def test_enter_sets_pending_for_typed_value_without_ask_button() -> None:
    """Enter marks pending even if the Ask button is disabled or the value lands on keyup."""
    sync_playwright, _expect = drive.import_playwright()
    with sync_playwright() as playwright:
        browser, page = drive.open_pending_sim(playwright)
        page.evaluate(
            """() => {
              const button = document.querySelector('[class*="st-key-ask_submit"] button');
              button.disabled = true;
              button.setAttribute('aria-disabled', 'true');
              const input = document.querySelector('[data-testid="stTextInput"] input');
              input.value = 'What is the penalty fee if Beta Labs breaks this agreement?';
              input.dispatchEvent(new KeyboardEvent('keydown', {
                key: 'Enter', bubbles: true, cancelable: true
              }));
            }"""
        )
        assert drive.pending(page)
        page.evaluate("() => window.__appAskPending.clearPending()")
        assert not drive.pending(page)

        page.evaluate(
            """() => {
              const input = document.querySelector('[data-testid="stTextInput"] input');
              input.value = '';
              input.dispatchEvent(new KeyboardEvent('keydown', {
                key: 'Enter', bubbles: true, cancelable: true
              }));
              input.value = 'What is the penalty fee if Beta Labs breaks this agreement?';
              input.dispatchEvent(new KeyboardEvent('keyup', {
                key: 'Enter', bubbles: true, cancelable: true
              }));
            }"""
        )
        assert drive.pending(page)
        page.evaluate("() => window.__appAskPending.clearPending()")
        page.evaluate(
            """() => {
              const input = document.querySelector('[data-testid="stTextInput"] input');
              input.value = '   ';
              input.dispatchEvent(new KeyboardEvent('keydown', {
                key: 'Enter', bubbles: true, cancelable: true
              }));
              input.dispatchEvent(new KeyboardEvent('keyup', {
                key: 'Enter', bubbles: true, cancelable: true
              }));
            }"""
        )
        assert not drive.pending(page)
        browser.close()
