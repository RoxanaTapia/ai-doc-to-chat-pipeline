// Let's talk form, and the ask click and Enter listeners.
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
    window.location.href = href;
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

