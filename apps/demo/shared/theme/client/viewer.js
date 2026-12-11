// PDF pane and the busy mark: scroll, zoom, open the file, then note that a question is in flight.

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

  // The step hold is a clone. A cited page inside it is not the live document.
  const liveNode = (selector) => {
    const nodes = document.querySelectorAll(selector);
    for (const node of nodes) {
      if (!node.closest("#app-step-hold")) return node;
    }
    return null;
  };

  // Move the PDF pane only. scrollIntoView would jump the chat and leave a gap.
  const scrollCitedPage = () => {
    const scroller = liveNode('[class*="st-key-pdf_scroll"]');
    const stamp = liveNode("[data-tour-step]");
    const step = stamp ? stamp.getAttribute("data-tour-step") : "";
    const marked = liveNode(".app-viewer__page.is-cited, [data-pdf-page].is-cited");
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

