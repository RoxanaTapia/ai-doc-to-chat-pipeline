// Chat scroll, and a page badge jumps the PDF pane.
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

