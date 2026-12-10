"""The tour in a browser: a pulse stops on click, and the page does not scroll."""

from __future__ import annotations

import browser_drive as drive


def test_tour_pulse_stops_on_click_and_the_page_does_not_scroll() -> None:
    drive.ensure_streamlit_unpatched()
    sync_playwright, _expect = drive.import_playwright()
    with drive.streamlit_server() as url:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 790})
            page.goto(url, wait_until="networkidle")
            page.get_by_role("button", name="Start the tour →", exact=True).first.wait_for(
                state="visible", timeout=60000
            )
            clicked = page.evaluate(
                """() => {
                  const nodes = [...document.querySelectorAll("button")];
                  const start = nodes.find((node) => {
                    if ((node.innerText || "").trim() !== "Start the tour →") return false;
                    const box = node.getBoundingClientRect();
                    return box.width > 8 && box.height > 8;
                  });
                  if (!start) return {found: false};
                  const name = getComputedStyle(start).animationName;
                  start.click();
                  return {
                    found: true,
                    name,
                    stopped: start.classList.contains("app-pulse-off"),
                    scroll: document.documentElement.scrollTop || document.body.scrollTop || 0,
                  };
                }"""
            )
            assert clicked["found"] is True
            assert clicked["name"] == "app-next-pulse"
            assert clicked["stopped"] is True
            assert clicked["scroll"] == 0
            browser.close()
    drive.ensure_streamlit_unpatched()
