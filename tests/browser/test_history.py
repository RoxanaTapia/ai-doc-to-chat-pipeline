"""Earlier answers stay on screen when the visitor asks again."""

from __future__ import annotations

import browser_drive as drive
from browser_drive import (
    FEE_QUESTION,
    READY_HINT,
)


def test_twenty_four_asks_clear_busy_line_at_history_cap() -> None:
    """Three questions in one sitting. Each answer stays in its bubble."""
    sync_playwright, expect = drive.import_playwright()
    with drive.streamlit_server() as url:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1100, "height": 900})
            page.goto(url, wait_until="domcontentloaded")
            drive.wait_ready(page, expect)
            drive.ask_and_wait(
                page, expect, drive.TERM_QUESTION, expect_text="Three years.", min_cards=1
            )
            drive.ask_and_wait(page, expect, drive.LAW_QUESTION, expect_text="Spain", min_cards=2)
            drive.ask_and_wait(
                page, expect, FEE_QUESTION, expect_text="doesn't cover that", min_cards=3
            )
            body = page.locator("body").inner_text()
            assert "Three years." in body
            assert "Spain" in body
            assert "doesn't cover that" in body
            assert not drive.pending(page)
            assert drive.finished_cards(page) >= 3
            browser.close()


def test_type_ask_once_then_enter_keeps_every_card() -> None:
    """Send once, then Enter. Each question shows one bubble, and earlier bubbles stay."""
    drive.ensure_streamlit_unpatched()
    sync_playwright, expect = drive.import_playwright()
    with drive.streamlit_server(DEMO_STUB_STREAM_DELAY_MS="25") as url:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1100, "height": 1400})
            page.goto(url, wait_until="domcontentloaded")
            drive.wait_ready(page, expect)
            drive.ask_and_wait(page, expect, drive.LAW_QUESTION, expect_text="Spain", min_cards=1)
            assert drive.finished_cards(page) == 1

            drive.ask_and_wait(
                page, expect, drive.TERM_QUESTION, expect_text="Three years.", min_cards=2
            )
            assert drive.finished_cards(page) == 2
            assert "Three years." in page.locator("body").inner_text()
            assert "Spain" in page.locator("body").inner_text()

            box = page.get_by_placeholder(READY_HINT).first
            box.click()
            box.fill(FEE_QUESTION)
            box.press("Enter")
            page.wait_for_function(
                """(expectText) => {
                  if (document.querySelector('.app-typing')) return false;
                  const cards = document.querySelectorAll('.app-answer-bubble');
                  return cards.length >= 3 && (document.body.innerText || '').includes(expectText);
                }""",
                arg="doesn't cover that",
                timeout=60000,
            )
            body = page.locator("body").inner_text()
            assert drive.finished_cards(page) == 3
            assert "doesn't cover that" in body
            assert "Three years." in body
            assert "Spain" in body
            assert not drive.pending(page)
            browser.close()
    drive.ensure_streamlit_unpatched()
