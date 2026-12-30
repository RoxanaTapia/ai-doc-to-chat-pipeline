"""The tour in a browser: a pulse stops on click, and the page does not scroll."""

from __future__ import annotations

import browser_drive as drive


def test_tour_pulse_stops_on_click_and_the_page_does_not_scroll() -> None:
    """Tour pulse stops on click and the page does not scroll."""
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


def test_step_change_keeps_the_cards_on_screen() -> None:
    """Start the tour must not flash an empty card while the next step arrives."""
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
            samples = page.evaluate(
                """() => new Promise((resolve) => {
                  const samples = [];
                  const start = performance.now();
                  const snap = () => {
                    const hold = document.getElementById("app-step-hold");
                    const outside = (node) => node && !node.closest("#app-step-hold");
                    const painted = [...document.querySelectorAll("[data-step-painted]")]
                      .filter((node) => outside(node) && !node.closest("[data-stale=\\"true\\"]"))
                      .map((node) => node.getAttribute("data-step-painted"));
                    samples.push({
                      hold: !!hold,
                      story: !!outside(document.querySelector(".app-story")),
                      head: !!outside(document.querySelector(".app-chat-head")),
                      painted: painted[0] || "",
                    });
                  };
                  const loop = () => {
                    snap();
                    if (performance.now() - start < 700) requestAnimationFrame(loop);
                    else resolve(samples);
                  };
                  const startBtn = [...document.querySelectorAll("button")].find((node) => {
                    const box = node.getBoundingClientRect();
                    return (node.innerText || "").trim() === "Start the tour →" && box.width > 8;
                  });
                  startBtn.click();
                  requestAnimationFrame(loop);
                })"""
            )
            assert samples
            assert any(not row["hold"] and row["painted"] == "2" and row["head"] for row in samples)
            assert all(row["hold"] or row["story"] or row["head"] for row in samples)
            browser.close()
    drive.ensure_streamlit_unpatched()
