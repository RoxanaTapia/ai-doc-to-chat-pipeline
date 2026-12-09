"""The history cap still clears the busy line."""

from __future__ import annotations

import browser_drive as drive
from browser_drive import (
    FEE_QUESTION,
    LAW_QUESTION,
    READY_HINT,
    TERM_CHIP,
)


def test_twenty_four_asks_clear_busy_line_at_history_cap() -> None:
    """Past 20 cards the oldest turn is dropped and the busy line still clears."""
    sync_playwright, expect = drive.import_playwright()
    with drive.streamlit_server() as url:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1100, "height": 900})
            page.goto(url, wait_until="domcontentloaded")
            drive.wait_ready(page, expect)
            box = page.get_by_placeholder(READY_HINT).first
            ask = page.get_by_role("button", name="Ask", exact=True)
            for n in range(1, 25):
                question = drive.cap_question(n)
                before = drive.ask_done_id(page)
                page.evaluate(
                    """(question) => {
                      window.__askGap = false;
                      window.__askSawPending = false;
                      const hasQuestion = () => Array.from(document.querySelectorAll(
                        '[class*="st-key-answer_card_"], [class*="st-key-refusal_card_"]'
                      )).some((card) => (card.textContent || '').includes(question));
                      const note = () => {
                        const pending = document.body.classList.contains('app-ask-pending');
                        if (pending) window.__askSawPending = true;
                        if (window.__askSawPending && !pending && !hasQuestion()) {
                          window.__askGap = true;
                        }
                      };
                      if (window.__askGapObs) window.__askGapObs.disconnect();
                      window.__askGapObs = new MutationObserver(note);
                      window.__askGapObs.observe(document.body, {
                        attributes: true,
                        childList: true,
                        subtree: true,
                        characterData: true,
                      });
                    }""",
                    question,
                )
                box.click()
                box.fill(question)
                expect(ask).to_be_enabled()
                ask.click()
                page.wait_for_function(
                    """(question) => {
                      if (window.__askGap) return false;
                      if (document.body.classList.contains('app-ask-pending')) return false;
                      return Array.from(document.querySelectorAll(
                        '[class*="st-key-answer_card_"], [class*="st-key-refusal_card_"]'
                      )).some((card) => (card.textContent || '').includes(question));
                    }""",
                    arg=question,
                    timeout=3000,
                )
                assert page.evaluate("() => window.__askSawPending === true")
                assert page.evaluate("() => window.__askGap === false")
                assert not drive.pending(page)
                assert drive.ask_done_id(page) != before
                assert drive.finished_cards(page) == min(n, 20)
            body = page.locator("body").inner_text()
            assert "slot-01" not in body
            assert "slot-05" in body
            assert "slot-24" in body
            browser.close()


def test_type_ask_once_then_enter_keeps_every_card() -> None:
    """Type and click Ask once, then Enter. Each question shows one card, and earlier cards stay.

    The stub stream pauses so the Ask click can land while the model call is still
    running, which is the rerun that used to drop the look-up. Starter chips are
    on screen until the first answer; after that they hide, so the chip is clicked
    first and its card has to survive the typed asks.
    """
    drive.ensure_streamlit_unpatched()
    sync_playwright, expect = drive.import_playwright()
    with drive.streamlit_server(DEMO_STUB_STREAM_DELAY_MS="25") as url:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1100, "height": 1400})
            page.goto(url, wait_until="domcontentloaded")
            drive.wait_ready(page, expect)
            expect(page.get_by_role("button", name=TERM_CHIP, exact=True)).to_be_visible()

            page.get_by_role("button", name=TERM_CHIP, exact=True).click()
            page.wait_for_function(
                """(expectText) => {
                  if (document.body.classList.contains('app-ask-pending')) return false;
                  const cards = document.querySelectorAll(
                    '[class*="st-key-answer_card_"], [class*="st-key-refusal_card_"]'
                  );
                  return cards.length >= 1 && (document.body.innerText || '').includes(expectText);
                }""",
                arg="Three years.",
                timeout=60000,
            )
            assert drive.finished_cards(page) == 1

            drive.ask_and_wait(page, expect, LAW_QUESTION, expect_text="Spain", min_cards=2)
            assert drive.finished_cards(page) == 2
            # The earlier answer stays in the page, collapsed to its question row.
            assert "Three years." in (page.locator("body").text_content() or "")
            assert "How long does this last?" in page.locator("body").inner_text()
            assert "Three years." not in page.locator("body").inner_text()

            box = page.get_by_placeholder(READY_HINT).first
            before = drive.ask_done_id(page)
            box.click()
            box.fill(FEE_QUESTION)
            box.press("Enter")
            page.wait_for_function(
                """([before, expectText]) => {
                  const done = document.getElementById('app-ask-done');
                  const id = done ? done.getAttribute('data-ask-id') : '0';
                  if (id === before) return false;
                  if (document.body.classList.contains('app-ask-pending')) return false;
                  const cards = document.querySelectorAll(
                    '[class*="st-key-answer_card_"], [class*="st-key-refusal_card_"]'
                  );
                  return cards.length >= 3 && (document.body.innerText || '').includes(expectText);
                }""",
                arg=[before, "doesn't cover that"],
                timeout=60000,
            )
            stored = page.locator("body").text_content() or ""
            body = page.locator("body").inner_text()
            assert drive.finished_cards(page) == 3
            assert "Three years." in stored
            assert "Spain" in stored
            assert "doesn't cover that" in body
            assert "How long does this last?" in body
            assert "Which law applies?" in body
            page.get_by_text("How long does this last? · Page", exact=False).click()
            expect(page.get_by_text("Three years.", exact=False).first).to_be_visible()
            assert not drive.pending(page)
            browser.close()
    drive.ensure_streamlit_unpatched()
