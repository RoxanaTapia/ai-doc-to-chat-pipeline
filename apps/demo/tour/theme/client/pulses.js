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
