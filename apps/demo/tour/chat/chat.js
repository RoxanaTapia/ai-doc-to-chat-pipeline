// Busy state: the status line, timing, and the failsafe.
(() => {
  // Idempotent: Streamlit may re-emit st.html on every rerun.
  if (window.__appAskBootBound) return;
  window.__appAskBootBound = true;

  // On a real ask, show the busy line via CSS on .app-status.
  // Earlier answer cards stay on screen. (No separate busy node.)
  const PENDING = "app-ask-pending";
  const askStarted = new Map();
  const askShown = new Map();
  const DONE_SEL = "#app-ask-done";
  const CARD_SEL = '[class*="st-key-answer_card_"], [class*="st-key-refusal_card_"]';
  const testHooks = () => window.__APP_ASK_TEST_HOOKS === true;
  const FAILSAFE_MS = () => {
    if (testHooks()) {
      const override = Number(window.__APP_ASK_FAILSAFE_MS);
      if (Number.isFinite(override) && override > 0) return override;
    }
    return 30000;
  };

  let pendingBaseline = null;
  let pendingKeys = [];
  let failsafeTimer = null;
  let clearRequest = 0;

  const askInput = () => document.querySelector('[data-testid="stTextInput"] input');

  const askControl = (fromEl) => {
    const wrap = fromEl && fromEl.closest ? fromEl.closest('[class*="st-key-ask_submit"]') : null;
    if (!wrap) return null;
    return wrap.querySelector("button") || wrap.querySelector('[data-testid^="stBaseButton"]') || wrap;
  };

  const askEnabled = (fromEl) => {
    const control = askControl(fromEl) || document.querySelector(
      '[class*="st-key-ask_submit"] button, [class*="st-key-ask_submit"] [data-testid^="stBaseButton"]'
    );
    if (!control) return false;
    if (control.disabled) return false;
    if (control.getAttribute("aria-disabled") === "true") return false;
    if (control.hasAttribute("disabled")) return false;
    return true;
  };

  const trimmedAskValue = () => ((askInput() && askInput().value) || "").trim();

  const readDoneId = () => {
    const el = document.querySelector(DONE_SEL);
    if (!el) return null;
    return el.getAttribute("data-ask-id") || "0";
  };

  const cardNodes = () => document.querySelectorAll(CARD_SEL);

  const cardKey = (el) => {
    const parts = String(el.className || "").split(/\s+/);
    for (const part of parts) {
      if (part.indexOf("st-key-answer_card_") === 0) return part;
      if (part.indexOf("st-key-refusal_card_") === 0) return part;
    }
    return "";
  };

  const clearFailsafe = () => {
    if (failsafeTimer !== null) {
      window.clearTimeout(failsafeTimer);
      failsafeTimer = null;
    }
  };

  const clearPending = () => {
    if (clearRequest) {
      window.cancelAnimationFrame(clearRequest);
      clearRequest = 0;
    }
    document.body.classList.remove(PENDING);
    pendingBaseline = null;
    pendingKeys = [];
    clearFailsafe();
  };

  const questionText = (fromEl) => {
    if (isChipButton(fromEl)) {
      const button = fromEl.closest("button") || fromEl;
      const raw = ((button && button.innerText) || "").trim();
      const cut = raw.lastIndexOf(": ");
      return cut === -1 ? raw : raw.slice(cut + 2).trim();
    }
    return trimmedAskValue();
  };

  const noteAskStart = (question) => {
    const text = (question || "").trim();
    if (!text || askShown.has(text)) return;
    askStarted.set(text, performance.now());
  };

  const formatAskSeconds = (ms) => {
    const seconds = Math.max(0, ms) / 1000;
    const shown = seconds >= 0.1 ? seconds.toFixed(1) : seconds.toFixed(2);
    // Same wording, capitals, and spacing as response_timing_caption.
    return "Answered in " + shown + "s";
  };

  // The time is an attribute. Rewriting the paragraph's children makes React
  // throw removeChild the next time that card leaves the page.
  const writeTiming = (el, label) => {
    const match = /^(.*\d(?:\.\d+)?)s$/.exec(label);
    const unit = document.createElement("span");
    unit.className = "app-timing__unit";
    if (!match) {
      el.setAttribute("data-time", label);
      return;
    }
    el.setAttribute("data-time", match[1]);
    el.setAttribute("data-unit", "s");
  };

  const timingNeedsPaint = (el, label) => {
    const match = /^(.*\d(?:\.\d+)?)s$/.exec(label);
    const want = match ? match[1] : label;
    return el.getAttribute("data-time") !== want;
  };

  const paintBrowserTimes = () => {
    const nodes = document.querySelectorAll("[data-ask-timing]");
    nodes.forEach((el) => {
      const question = el.getAttribute("data-ask-question") || "";
      if (askShown.has(question)) {
        const saved = askShown.get(question);
        if (timingNeedsPaint(el, saved)) writeTiming(el, saved);
        return;
      }
      const started = askStarted.get(question);
      if (started == null) return;
      const card = el.closest(
        '[class*="st-key-answer_card_"], [class*="st-key-refusal_card_"]'
      );
      if (!card) return;
      const label = formatAskSeconds(performance.now() - started);
      askShown.set(question, label);
      askStarted.delete(question);
      if (timingNeedsPaint(el, label)) writeTiming(el, label);
    });
  };
