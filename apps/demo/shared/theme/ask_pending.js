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

  const scrollHighlightedPassage = () => {
    const anchors = document.querySelectorAll(".app-page-anchor");
    anchors.forEach((anchor) => {
      if (anchor.dataset.scrolled === "1") return;
      const ratio = parseFloat(anchor.getAttribute("data-highlight-top") || "");
      if (!Number.isFinite(ratio)) return;
      const sheet = anchor.closest('[class*="st-key-page_sheet"]');
      if (!sheet) return;
      const img = sheet.querySelector("img");
      if (!img) return;
      const imgBox = img.getBoundingClientRect();
      const sheetBox = sheet.getBoundingClientRect();
      if (!(imgBox.height >= 20)) return;
      const delta = imgBox.top - sheetBox.top + imgBox.height * ratio - sheet.clientHeight * 0.28;
      sheet.scrollTop += delta;
      anchor.dataset.scrolled = "1";
    });
  };

  const openPdfInNewTab = (event) => {
    const target = event.target;
    if (!target || !target.closest) return;
    const link = target.closest("a.app-pdf-open");
    if (!link) return;
    event.preventDefault();
    const href = link.getAttribute("href") || "";
    if (!href) return;
    if (href.indexOf("data:application/pdf") !== 0) {
      window.open(href, "_blank", "noopener");
      return;
    }
    const comma = href.indexOf(",");
    const binary = atob(href.slice(comma + 1));
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i !== binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
    const url = URL.createObjectURL(new Blob([bytes], { type: "application/pdf" }));
    window.open(url, "_blank", "noopener");
  };

  const closeSheetOnEsc = (event) => {
    if (event.key !== "Escape") return;
    const target = event.target;
    if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA")) return;
    const button = document.querySelector('[class*="st-key-sheet_close"] button');
    if (!button) return;
    button.click();
  };

  const markPending = () => {
    // A repeat Enter/click in the same ask must not resnapshot or reset the failsafe.
    if (document.body.classList.contains(PENDING)) return;
    const cards = cardNodes();
    pendingKeys = [];
    for (const card of cards) {
      const key = cardKey(card);
      if (key) pendingKeys.push(key);
    }
    pendingBaseline = readDoneId();
    document.body.classList.add(PENDING);
    // The busy line lives in the status row. Bring that row back if the chat has moved on.
    const status = document.querySelector(".app-status");
    if (status && status.getBoundingClientRect && status.scrollIntoView) {
      const box = status.getBoundingClientRect();
      if (48 > box.top || box.bottom > window.innerHeight) {
        status.scrollIntoView({ block: "center", inline: "nearest" });
      }
    }
    clearFailsafe();
    failsafeTimer = window.setTimeout(() => {
      clearPending();
    }, FAILSAFE_MS());
  };

  const historyCap = (done) => {
    const raw = Number(done.getAttribute("data-ask-cap"));
    if (Number.isFinite(raw) && raw > 0) return raw;
    return 0;
  };

  // Done id moved on, the card for that id is present, earlier cards are back,
  // and the typing line is gone. At the cap the oldest card is dropped.
  const answerReady = () => {
    if (!document.body.classList.contains(PENDING)) return false;
    const done = document.querySelector(DONE_SEL);
    if (!done) return false;
    const id = done.getAttribute("data-ask-id") || "0";
    if (pendingBaseline !== null && id === pendingBaseline) return false;
    if (document.querySelector(".app-typing")) return false;
    const now = [];
    for (const card of cardNodes()) {
      const key = cardKey(card);
      if (key) now.push(key);
    }
    const wantAnswer = "st-key-answer_card_" + id;
    const wantRefusal = "st-key-refusal_card_" + id;
    let fresh = false;
    for (const key of now) {
      if (key === wantAnswer || key === wantRefusal) fresh = true;
    }
    if (!fresh) return false;
    const cap = historyCap(done);
    const atCap = cap > 0 && pendingKeys.length >= cap;
    // Cards paint oldest first, so the first key is the one the cap drops.
    const oldest = pendingKeys.length ? pendingKeys[0] : "";
    for (const key of pendingKeys) {
      if (atCap && key === oldest) continue;
      if (now.indexOf(key) === -1) return false;
    }
    return true;
  };

  const scheduleClear = () => {
    if (clearRequest) return;
    clearRequest = window.requestAnimationFrame(() => {
      clearRequest = 0;
      if (!answerReady()) return;
      clearPending();
      scrollCitedPage();
    });
  };

  // Move the PDF pane only. scrollIntoView would jump the chat and leave a gap.
  const scrollCitedPage = () => {
    const scroller = document.querySelector('[class*="st-key-pdf_scroll"]');
    const stamp = document.querySelector("[data-tour-step]");
    const step = stamp ? stamp.getAttribute("data-tour-step") : "";
    const marked = document.querySelector(".app-viewer__page.is-cited, [data-pdf-page].is-cited");
    if (!scroller) return;
    if (step !== window.__tourStep) {
      window.__tourStep = step;
      if (!marked) scroller.scrollTop = 0;
    }
    if (!marked) return;
    const top = marked.getBoundingClientRect().top - scroller.getBoundingClientRect().top;
    scroller.scrollTop += top - 8;
  };

  const bindPageScroll = () => {
    const root = document.querySelector('[class*="st-key-pdf_scroll"]');
    if (!root) return;
    root.querySelectorAll("img").forEach((img) => {
      if (img.dataset.boundScroll === "1") return;
      img.dataset.boundScroll = "1";
      img.addEventListener("load", scrollCitedPage);
    });
  };

  const zoomViewer = (direction) => {
    const scroller = document.querySelector('[class*="st-key-pdf_scroll"]');
    if (!scroller) return;
    const current = Number(scroller.dataset.zoom || "1");
    const next = direction === "in" ? Math.min(2.2, current + 0.2) : Math.max(0.6, current - 0.2);
    scroller.dataset.zoom = String(next);
    scroller.style.setProperty("--viewer-zoom", String(next));
    paintViewerChrome();
  };

  const viewerPages = () => {
    const scroller = document.querySelector('[class*="st-key-pdf_scroll"]');
    if (!scroller) return [];
    return Array.prototype.slice.call(scroller.querySelectorAll(".app-viewer__page"));
  };

  const viewerPageIndex = () => {
    const scroller = document.querySelector('[class*="st-key-pdf_scroll"]');
    const pages = viewerPages();
    if (!scroller || !pages.length) return 0;
    const edge = scroller.getBoundingClientRect().top + 24;
    let best = 0;
    let bestGap = 100000;
    pages.forEach((node, index) => {
      const gap = Math.abs(node.getBoundingClientRect().top - edge);
      if (bestGap - gap > 0) {
        bestGap = gap;
        best = index;
      }
    });
    return best;
  };

  const paintViewerChrome = () => {
    const pages = viewerPages();
    const label = document.querySelector("[data-viewer-page-label]");
    if (label && pages.length) {
      const nextLabel = String(viewerPageIndex() + 1) + " / " + String(pages.length);
      if (label.textContent !== nextLabel) label.textContent = nextLabel;
    }
    const scroller = document.querySelector('[class*="st-key-pdf_scroll"]');
    const zoom = document.querySelector("[data-viewer-zoom-label]");
    if (!scroller || !zoom) return;
    const current = Number(scroller.dataset.zoom || "1");
    const zoomText = String(Math.round(current * 100)) + "%";
    if (zoom.textContent !== zoomText) zoom.textContent = zoomText;
  };

  const moveViewerPage = (direction) => {
    const scroller = document.querySelector('[class*="st-key-pdf_scroll"]');
    const pages = viewerPages();
    if (!scroller || !pages.length) return;
    let index = viewerPageIndex();
    if (direction === "next") index = Math.min(pages.length - 1, index + 1);
    if (direction === "prev") index = Math.max(0, index - 1);
    const node = pages[index];
    const top = node.getBoundingClientRect().top - scroller.getBoundingClientRect().top;
    scroller.scrollTop = scroller.scrollTop + top - 8;
    paintViewerChrome();
  };

  const bindViewerChrome = () => {
    const scroller = document.querySelector('[class*="st-key-pdf_scroll"]');
    if (!scroller) return;
    if (scroller.dataset.viewerBound !== "1") {
      scroller.dataset.viewerBound = "1";
      scroller.addEventListener("scroll", paintViewerChrome, { passive: true });
    }
    paintViewerChrome();
  };

  const isChipButton = (el) => {
    if (!el || !el.closest) return false;
    return !!el.closest('[class*="st-key-chip_"]');
  };

  const isAskSubmit = (el) => {
    if (!el || !el.closest) return false;
    return !!el.closest('[class*="st-key-ask_submit"]');
  };

  const isAskInput = (el) => {
    if (!el || el.tagName !== "INPUT") return false;
    return !!(el.closest && el.closest('[data-testid="stTextInput"]'));
  };

  const onClick = (event) => {
    // Primary button only (ignore right-click / aux buttons).
    if (typeof event.button === "number" && event.button !== 0) return;
    if (event.defaultPrevented) return;
    const t = event.target;
    if (isChipButton(t)) {
      if (t.closest && t.closest('[class*="st-key-chat_frame"]')) return;
      noteAskStart(questionText(t));
      markPending();
      return;
    }
    if (!isAskSubmit(t)) return;
    if (!askEnabled(t)) return;
    if (!trimmedAskValue()) return;
    noteAskStart(trimmedAskValue());
    markPending();
  };

  const isEnterKey = (event) => event.key === "Enter" || event.key === "NumpadEnter";

  // Enter commits the text input on keypress, after keydown. Mark on keydown,
  // keypress, and keyup so a value that is only visible after keydown still counts.
  // Do not require the Ask button: it can be missing or disabled while Enter still submits.
  const onEnter = (event) => {
    if (!isEnterKey(event)) return;
    if (event.isComposing || event.keyCode === 229) return;
    const t = event.target;
    if (!isAskInput(t)) return;
    if (t.closest && t.closest('[class*="chat_form_"], [data-testid="stForm"]')) return;
    if (t.disabled || t.getAttribute("aria-disabled") === "true") return;
    if (!((t.value || "").trim())) return;
    noteAskStart((t.value || "").trim());
    markPending();
  };

  document.addEventListener("click", (event) => {
    const zoom = event.target && event.target.closest && event.target.closest("[data-viewer-zoom]");
    if (zoom) {
      event.preventDefault();
      zoomViewer(zoom.getAttribute("data-viewer-zoom"));
      return;
    }
    const move = event.target && event.target.closest && event.target.closest("[data-viewer-move]");
    if (!move) return;
    event.preventDefault();
    moveViewerPage(move.getAttribute("data-viewer-move"));
  }, true);
  const closeMailHref = (form) => {
    const name = ((form.querySelector("[name=name]") || {}).value || "").trim();
    const email = ((form.querySelector("[name=email]") || {}).value || "").trim();
    const message = ((form.querySelector("[name=message]") || {}).value || "").trim();
    const hint = form.querySelector(".app-close__hint");
    if (!name || !email || !message) {
      if (hint) hint.hidden = false;
      return "";
    }
    if (hint) hint.hidden = true;
    const to = form.getAttribute("data-mail") || "";
    const body = "Name: " + name + "\nEmail: " + email + "\n\n" + message;
    const subject = encodeURIComponent("Ask your document demo");
    return "mailto:" + to + "?subject=" + subject + "&body=" + encodeURIComponent(body);
  };

  document.addEventListener("submit", (event) => {
    const form = event.target && event.target.closest && event.target.closest("[data-close-form]");
    if (!form) return;
    event.preventDefault();
    const href = closeMailHref(form);
    if (!href) return;
    if (typeof window.__openMail === "function") {
      window.__openMail(href);
      return;
    }
    window.location.href = href;
  }, true);
  document.addEventListener("click", (event) => {
    const copy = event.target && event.target.closest && event.target.closest("[data-copy-email]");
    if (!copy) return;
    event.preventDefault();
    const value = copy.getAttribute("data-copy-email") || "";
    const mark = () => { copy.textContent = "Copied"; };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(value).then(mark, mark);
      return;
    }
    mark();
  }, true);
  document.addEventListener("click", (event) => {
    const toggle = event.target && event.target.closest && event.target.closest(".app-doc-toggle");
    if (!toggle) return;
    event.preventDefault();
    event.stopPropagation();
    const pane = document.querySelector('[class*="st-key-pdf_scroll"]');
    if (!pane) return;
    pane.scrollIntoView({ block: "nearest", inline: "nearest" });
    if (!pane.hasAttribute("tabindex")) pane.setAttribute("tabindex", "-1");
    pane.focus();
  }, true);
  document.addEventListener("click", openPdfInNewTab, true);
  document.addEventListener("click", onClick, true);
  document.addEventListener("keydown", closeSheetOnEsc, true);
  document.addEventListener("keydown", onEnter, true);
  document.addEventListener("keypress", onEnter, true);
  document.addEventListener("keyup", onEnter, true);

  const bindYourTurnChat = () => {
    const root = document.querySelector('[class*="st-key-tour_chat"]');
    if (!root) return;
    const mark = root.querySelector(".app-chat");
    const count = mark ? mark.getAttribute("data-chat-count") || "0" : "0";
    const phase = mark ? mark.getAttribute("data-chat-phase") || "done" : "done";
    const token = count + ":" + phase;
    if (root.dataset.chatBound === "1" && root.dataset.chatToken === token) return;
    const firstBind = root.dataset.chatBound !== "1";
    root.dataset.chatBound = "1";
    root.dataset.chatToken = token;
    const saved = window.__yourTurnChat || { token: "", top: 0 };
    let lock = true;
    const pinBubble = () => {
      const spacer = root.querySelector(".app-chat-spacer");
      if (spacer) spacer.style.height = root.clientHeight + "px";
      const bubbles = root.querySelectorAll(".app-you-ask");
      if (!bubbles.length) return;
      const last = bubbles[bubbles.length - 1];
      const delta = last.getBoundingClientRect().top - root.getBoundingClientRect().top;
      root.scrollTop = root.scrollTop + delta;
    };
    const place = () => {
      if (saved.token === token) root.scrollTop = saved.top;
      else pinBubble();
      window.__yourTurnChat = { token: token, top: root.scrollTop };
    };
    if (firstBind) {
      root.addEventListener("scroll", () => {
        if (lock) return;
        window.__yourTurnChat = { token: token, top: root.scrollTop };
      }, { passive: true });
    }
    place();
    window.requestAnimationFrame(() => {
      place();
      lock = false;
    });
  };

  const jumpPdfPage = (event) => {
    const target = event.target;
    if (!target || !target.closest) return;
    const badge = target.closest("[data-pdf-jump]");
    if (!badge || !badge.closest('[class*="st-key-tour_chat"]')) return;
    event.preventDefault();
    event.stopPropagation();
    const pageNo = badge.getAttribute("data-pdf-jump") || "";
    const scroller = document.querySelector('[class*="st-key-pdf_scroll"]');
    if (!scroller || !pageNo) return;
    const pages = scroller.querySelectorAll(".app-viewer__page");
    pages.forEach((node) => {
      const on = node.getAttribute("data-pdf-page") === pageNo;
      node.classList.toggle("is-cited", on);
      const image = imageAfter(node);
      if (image) image.classList.toggle("is-cited-page", on);
    });
    const marked = scroller.querySelector('.app-viewer__page.is-cited');
    if (!marked) return;
    const top = marked.getBoundingClientRect().top - scroller.getBoundingClientRect().top;
    scroller.scrollTop = scroller.scrollTop + top - 8;
  };
  document.addEventListener("click", jumpPdfPage, true);

  const imageAfter = (node) => {
    let next = node.nextElementSibling;
    while (next) {
      const image = next.querySelector ? next.querySelector("img") : null;
      if (image) return image.parentElement || image;
      if (next.getAttribute && next.getAttribute("data-pdf-page")) return null;
      next = next.nextElementSibling;
    }
    return null;
  };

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

  const obs = new MutationObserver(() => {
    pinFooter();
    syncPending();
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
