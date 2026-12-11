// Footer pin, then the observer that keeps the page in sync.

  const pinFooter = () => {
    const footer = document.querySelector("footer.dk-footer:not(#app-footer-pin)");
    if (!footer) return;
    let clone = document.getElementById("app-footer-pin");
    if (!clone) {
      clone = document.createElement("footer");
      clone.id = "app-footer-pin";
      clone.className = "dk-footer";
      document.body.appendChild(clone);
    }
    const html = footer.innerHTML;
    if (clone.dataset.html !== html) {
      clone.innerHTML = html;
      clone.dataset.html = html;
    }
    footer.classList.remove("dk-footer");
    footer.classList.add("app-footer-source");
  };

  // A step click reruns the page. The new right card is empty until its
  // widgets arrive, so keep a picture of the current cards until the new
  // step has painted.
  const STEP_BTN = '[class*="st-key-step_next_"] button, [class*="st-key-step_finish"] button, [class*="st-key-tour_restart"] button';
  let heldStep = "";
  let holdTimer = 0;

  const paneRow = () => {
    const mark = document.querySelector(".app-pane, .app-pane-right");
    return mark ? mark.closest('[data-testid="stHorizontalBlock"]') : null;
  };

  const paintedStep = () => {
    const nodes = document.querySelectorAll("[data-step-painted]");
    for (const node of nodes) {
      if (node.closest("#app-step-hold")) continue;
      if (node.closest('[data-stale="true"]')) continue;
      return node.getAttribute("data-step-painted") || "";
    }
    return "";
  };

  const dropHold = () => {
    const hold = document.getElementById("app-step-hold");
    if (hold) hold.remove();
    if (holdTimer) {
      clearTimeout(holdTimer);
      holdTimer = 0;
    }
  };

  const takeHold = () => {
    dropHold();
    const row = paneRow();
    if (!row) return;
    const rect = row.getBoundingClientRect();
    if (!(rect.width >= 8) || !(rect.height >= 8)) return;
    heldStep = paintedStep();
    const hold = row.cloneNode(true);
    const from = row.querySelectorAll('[class*="st-key-pdf_scroll"]');
    const copied = hold.querySelectorAll('[class*="st-key-pdf_scroll"]');
    let index = 0;
    for (const source of from) {
      const target = copied[index];
      index += 1;
      if (!target) break;
      target.scrollTop = source.scrollTop;
      target.scrollLeft = source.scrollLeft;
    }
    hold.id = "app-step-hold";
    hold.style.position = "fixed";
    hold.style.left = rect.left + "px";
    hold.style.top = rect.top + "px";
    hold.style.width = rect.width + "px";
    hold.style.height = rect.height + "px";
    hold.style.margin = "0";
    hold.style.zIndex = "40";
    hold.style.pointerEvents = "none";
    document.body.appendChild(hold);
    holdTimer = setTimeout(dropHold, 1500);
  };

  const releaseStepHold = () => {
    if (!document.getElementById("app-step-hold")) return;
    const now = paintedStep();
    if (now && now !== heldStep) dropHold();
  };

  document.addEventListener("click", (event) => {
    const button = event.target && event.target.closest && event.target.closest(STEP_BTN);
    if (!button || button.disabled) return;
    takeHold();
  }, true);

  const obs = new MutationObserver(() => {
    pinFooter();
    syncPending();
    releaseStepHold();
  });
  const start = () => {
    obs.observe(document.body, { childList: true, subtree: true, attributes: true });
    pinFooter();
    syncPending();
  };
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", start);
  } else {
    start();
  }
})();
