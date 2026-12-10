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
