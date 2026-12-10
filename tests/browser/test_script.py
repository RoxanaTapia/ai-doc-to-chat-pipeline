"""The ask-pending script keeps the busy line until the card is ready."""

from __future__ import annotations

import browser_drive as drive


def test_done_marker_before_cards_does_not_clear() -> None:
    """Slot clear and a done id with no cards must keep the busy line up."""
    sync_playwright, _expect = drive.import_playwright()
    with sync_playwright() as playwright:
        browser, page = drive.open_pending_sim(playwright)
        page.evaluate("() => window.__appAskPending.markPending()")
        assert drive.pending(page)
        page.evaluate(
            """() => {
              const done = document.getElementById('app-ask-done');
              if (done) done.remove();
              const card = document.querySelector('.st-key-answer_card_1');
              if (card) card.remove();
            }"""
        )
        drive.raf_settle(page)
        assert drive.pending(page)

        page.evaluate(
            """() => {
              const done = document.createElement('div');
              done.id = 'app-ask-done';
              done.setAttribute('data-ask-id', '2');
              document.body.appendChild(done);
            }"""
        )
        drive.raf_settle(page)
        assert drive.pending(page)
        assert page.locator('[class*="st-key-answer_card_"]').count() == 0

        page.evaluate(
            """() => {
              const card = document.createElement('div');
              card.className = 'st-key-answer_card_2';
              card.textContent = 'New answer';
              document.body.appendChild(card);
            }"""
        )
        drive.raf_settle(page)
        assert drive.pending(page)

        page.evaluate(
            """() => {
              const card = document.createElement('div');
              card.className = 'st-key-answer_card_1';
              card.textContent = 'Earlier answer';
              document.body.appendChild(card);
            }"""
        )
        drive.raf_settle(page)
        assert not drive.pending(page)
        assert page.locator('[class*="st-key-answer_card_"]').count() == 2
        browser.close()


def test_cards_return_in_the_same_frame_as_the_answer() -> None:
    """Busy clears only once the new card and the earlier card are both present."""
    sync_playwright, _expect = drive.import_playwright()
    with sync_playwright() as playwright:
        browser, page = drive.open_pending_sim(playwright)
        page.evaluate("() => window.__appAskPending.markPending()")
        result = page.evaluate(
            """() => new Promise((resolve) => {
              let clearedEarly = false;
              const cardCount = () => document.querySelectorAll(
                '[class*="st-key-answer_card_"], [class*="st-key-refusal_card_"]'
              ).length;
              const watch = new MutationObserver(() => {
                if (!document.body.classList.contains('app-ask-pending') && cardCount() < 2) {
                  clearedEarly = true;
                }
              });
              watch.observe(document.body, {attributes: true, childList: true, subtree: true});
              const oldDone = document.getElementById('app-ask-done');
              if (oldDone) oldDone.remove();
              const oldCard = document.querySelector('.st-key-answer_card_1');
              if (oldCard) oldCard.remove();
              const newer = document.createElement('div');
              newer.className = 'st-key-answer_card_2';
              newer.textContent = 'New answer';
              const earlier = document.createElement('div');
              earlier.className = 'st-key-answer_card_1';
              earlier.textContent = 'Earlier answer';
              const done = document.createElement('div');
              done.id = 'app-ask-done';
              done.setAttribute('data-ask-id', '2');
              document.body.appendChild(newer);
              document.body.appendChild(earlier);
              document.body.appendChild(done);
              requestAnimationFrame(() => requestAnimationFrame(() => {
                resolve({
                  pending: document.body.classList.contains('app-ask-pending'),
                  cards: cardCount(),
                  clearedEarly,
                });
              }));
            })"""
        )
        assert result["clearedEarly"] is False
        assert result["pending"] is False
        assert result["cards"] == 2
        browser.close()


def test_cap_keeps_busy_until_earlier_cards_return() -> None:
    """At the card cap, dropping the oldest card still clears once the rest are back."""
    sync_playwright, _expect = drive.import_playwright()
    with sync_playwright() as playwright:
        browser, page = drive.open_pending_sim(playwright)
        page.evaluate(
            """() => {
              const done = document.getElementById('app-ask-done');
              done.setAttribute('data-ask-id', '20');
              done.setAttribute('data-ask-cap', '20');
              const seeded = document.querySelector('.st-key-answer_card_1');
              if (seeded) seeded.remove();
              for (let n = 1; n <= 20; n += 1) {
                const card = document.createElement('div');
                card.className = 'st-key-answer_card_' + n;
                card.textContent = 'card ' + n;
                document.body.appendChild(card);
              }
              window.__appAskPending.markPending();
            }"""
        )
        assert drive.pending(page)
        page.evaluate(
            """() => {
              document.querySelectorAll(
                '[class*="st-key-answer_card_"], [class*="st-key-refusal_card_"]'
              ).forEach((node) => node.remove());
              const oldDone = document.getElementById('app-ask-done');
              if (oldDone) oldDone.remove();
              const done = document.createElement('div');
              done.id = 'app-ask-done';
              done.setAttribute('data-ask-id', '21');
              done.setAttribute('data-ask-cap', '20');
              document.body.appendChild(done);
              const fresh = document.createElement('div');
              fresh.className = 'st-key-answer_card_21';
              fresh.textContent = 'card 21';
              document.body.appendChild(fresh);
            }"""
        )
        drive.raf_settle(page)
        assert drive.pending(page)

        page.evaluate(
            """() => {
              for (let n = 2; n <= 20; n += 1) {
                const card = document.createElement('div');
                card.className = 'st-key-answer_card_' + n;
                card.textContent = 'card ' + n;
                document.body.appendChild(card);
              }
            }"""
        )
        drive.raf_settle(page)
        assert not drive.pending(page)
        assert page.locator(".st-key-answer_card_1").count() == 0
        assert page.locator(".st-key-answer_card_21").count() == 1
        assert page.locator('[class*="st-key-answer_card_"]').count() == 20
        browser.close()


def test_repeat_enter_does_not_reset_failsafe() -> None:
    """A second Enter while pending must not push the 30s failsafe back."""
    sync_playwright, _expect = drive.import_playwright()
    with sync_playwright() as playwright:
        browser, page = drive.open_pending_sim(playwright)
        page.evaluate(
            """() => {
              window.__APP_ASK_FAILSAFE_MS = 1000;
              const input = document.querySelector('[data-testid="stTextInput"] input');
              input.value = 'How long does this agreement last?';
              input.dispatchEvent(new KeyboardEvent('keydown', {
                key: 'Enter', bubbles: true, cancelable: true
              }));
            }"""
        )
        assert drive.pending(page)
        page.wait_for_timeout(700)
        page.evaluate(
            """() => {
              const input = document.querySelector('[data-testid="stTextInput"] input');
              input.dispatchEvent(new KeyboardEvent('keyup', {
                key: 'Enter', bubbles: true, cancelable: true
              }));
            }"""
        )
        assert drive.pending(page)
        page.wait_for_timeout(500)
        assert not drive.pending(page)
        browser.close()
