// Pulses on Send, Next, and the contact button. A click stops the one that was hit.
  const cueAttention = () => {
    document.querySelectorAll(
      '[class*="st-key-step_next_"] button, [class*="st-key-step_finish"] button'
    ).forEach((button) => {
      if (button.dataset.pulseBound) return;
      button.dataset.pulseBound = "1";
      button.addEventListener("click", () => button.classList.add("app-pulse-off"));
    });

    const input = document.querySelector('[class*="st-key-your_box"] input');
    if (input && !input.dataset.cueBound) {
      input.dataset.cueBound = "1";
      const sync = () => {
        const typed = ((input.value || "").trim().length > 0);
        input.classList.toggle("app-await-type", !typed);
        const form = input.closest('[data-testid="stForm"]');
        const send = form && form.querySelector('[data-testid="stFormSubmitButton"] button');
        if (send) send.classList.toggle("app-send-live", typed && !send.classList.contains("app-pulse-off"));
      };
      input.addEventListener("input", sync);
      const form = input.closest('[data-testid="stForm"]');
      const send = form && form.querySelector('[data-testid="stFormSubmitButton"] button');
      if (send) {
        send.addEventListener("click", () => {
          send.classList.add("app-pulse-off");
          send.classList.remove("app-send-live");
          input.classList.remove("app-await-type");
        });
      }
      if (!window.__yourTurnFocused && !((input.value || "").trim())) {
        window.__yourTurnFocused = true;
        input.focus({ preventScroll: true });
      }
      sync();
    }
    if (!input) window.__yourTurnFocused = false;

    document.querySelectorAll(
      '[class*="st-key-chat_frame"]:has(.app-send-glow) [data-testid="stFormSubmitButton"] button'
    ).forEach((send) => {
      if (send.dataset.sendBound) return;
      send.dataset.sendBound = "1";
      send.addEventListener("click", () => send.classList.add("app-pulse-off"));
    });

    const form = document.querySelector("[data-close-form]");
    if (form && !form.dataset.pulseBound) {
      form.dataset.pulseBound = "1";
      const button = form.querySelector(".app-close__send");
      const sync = () => {
        if (!button || button.classList.contains("app-pulse-off")) return;
        const ready = ["name", "email", "message"].every((name) => {
          const field = form.querySelector("[name=" + name + "]");
          return field && (field.value || "").trim();
        });
        button.classList.toggle("is-ready", ready);
        button.classList.toggle("is-hint", !ready);
      };
      form.addEventListener("input", sync);
      form.addEventListener("submit", () => {
        if (!button) return;
        button.classList.add("app-pulse-off");
        button.classList.remove("is-ready", "is-hint");
      });
      sync();
    }
  };

  const syncPending = () => {
    paintBrowserTimes();
    scrollHighlightedPassage();
    bindPageScroll();
    scrollCitedPage();
    bindYourTurnChat();
    bindViewerChrome();
    cueAttention();
    if (!answerReady()) return;
    // Drop the busy line in the same frame as the cards, not when the marker first changes.
    scheduleClear();
  };

  // Test-only hooks (enable with window.__APP_ASK_TEST_HOOKS = true before load).
  if (testHooks()) {
    window.__appAskPending = {
      markPending,
      clearPending,
      isPending: () => document.body.classList.contains(PENDING),
    };
  }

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
