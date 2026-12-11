(() => {
  const boot = document.getElementById("app-boot");
  if (!boot) return;

  const BOOT_TEXT = "Reading the contract";
  const SLOW_TEXT = "Still starting up…";
  const SLOW_MS = 8000;
  const FAILSAFE_MS = 30000;
  // Theme CSS arrives via Streamlit markdown after the shell paints; bound the wait.
  const THEME_GATE_MS = 4000;

  const labelEl = () => boot.querySelector(".app-boot__label");

  const isVis = (el) => {
    if (!el) return false;
    const r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return false;
    const cs = getComputedStyle(el);
    return cs.visibility !== "hidden" && cs.display !== "none" && parseFloat(cs.opacity || "1") > 0.01;
  };

  const ready = () => {
    const h1 = document.querySelector('[data-testid="stHeading"] h1, h1');
    const input = document.querySelector('[data-testid="stTextInput"] input');
    const status = document.querySelector(".app-status");
    const story = document.querySelector(
      '[class*="st-key-step_next_story"] button, button[class*="st-key-step_next_story"]'
    );
    const hero = document.querySelector(".app-hero__title");
    if (story && hero && isVis(story) && isVis(hero)) return true;
    if (h1 && story && isVis(h1) && isVis(story)) return true;
    if (!h1 || !input) return false;
    const h1Box = h1.getBoundingClientRect();
    const inputBox = input.getBoundingClientRect();
    return h1Box.height > 0 && inputBox.height > 0 && (!!status || inputBox.width > 0);
  };

  // Injected theme sets --app-bg; that means the stylesheet is in the DOM and applied.
  const themeApplied = () =>
    getComputedStyle(document.documentElement).getPropertyValue("--app-bg").trim() !== "";

  // Script exceptions, alerts, and the connection-error dialog must not stay covered.
  const hasErrorSurface = () => {
    const selectors = [
      '[data-testid="stException"]',
      '[data-testid="stAlert"]',
      '[data-testid="stNotification"]',
      '[data-testid="stConnectionStatus"]',
      '[data-testid="stModal"]',
      ".stException",
      "[class*='stException']",
    ];
    for (const sel of selectors) {
      const el = document.querySelector(sel);
      if (isVis(el)) return true;
    }
    const dialogs = document.querySelectorAll('[role="dialog"], [role="alertdialog"]');
    for (const el of dialogs) {
      if (!isVis(el)) continue;
      const text = (el.innerText || "").toLowerCase();
      if (
        text.includes("connection error")
        || text.includes("connecting")
        || text.includes("script execution error")
        || text.includes("exception")
      ) {
        return true;
      }
    }
    return false;
  };

  const dismiss = () => {
    if (boot.dataset.done === "1") return;
    boot.dataset.done = "1";
    window.setTimeout(() => boot.setAttribute("hidden", ""), 180);
  };

  // After the ask shell is up: theme applied (or timeout) → fonts.ready → one frame.
  const settleThemeThenDismiss = () => {
    const started = performance.now();
    let settling = false;

    const afterFonts = (next) => {
      const fonts = document.fonts;
      if (!fonts || !fonts.ready) {
        next();
        return;
      }
      let finished = false;
      const once = () => {
        if (finished) return;
        finished = true;
        next();
      };
      fonts.ready.then(once, once);
      window.setTimeout(once, Math.max(0, THEME_GATE_MS - (performance.now() - started)));
    };

    const poll = () => {
      if (boot.dataset.done === "1" || settling) return;
      if (hasErrorSurface()) {
        dismiss();
        return;
      }
      if (themeApplied() || performance.now() - started >= THEME_GATE_MS) {
        settling = true;
        afterFonts(() => {
          window.requestAnimationFrame(() => dismiss());
        });
        return;
      }
      window.requestAnimationFrame(poll);
    };

    poll();
  };

  const started = performance.now();

  const tick = () => {
    if (boot.dataset.done === "1") return;
    const elapsed = performance.now() - started;
    const label = labelEl();
    if (elapsed >= SLOW_MS && label && label.textContent === BOOT_TEXT) {
      label.textContent = SLOW_TEXT;
      const dots = boot.querySelector(".app-boot__dots");
      if (dots) dots.setAttribute("hidden", "");
    }
    if (hasErrorSurface() || elapsed >= FAILSAFE_MS) {
      dismiss();
      return;
    }
    if (ready()) {
      settleThemeThenDismiss();
      return;
    }
    window.requestAnimationFrame(tick);
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => window.requestAnimationFrame(tick));
  } else {
    window.requestAnimationFrame(tick);
  }
})();

/* Light and dark pill. Same cookie and localStorage key as the home page.
   Nothing saved stays light. A saved auto keeps following this device. */
(function () {
  var COOKIE = "rt_theme";
  var STORAGE = "theme";

  function domain() {
    var host = location.hostname || "";
    var suffix = ".roxanatapia.dev";
    if (host === "roxanatapia.dev") return "; Domain=.roxanatapia.dev";
    if (host.length > suffix.length && host.slice(host.length - suffix.length) === suffix) {
      return "; Domain=.roxanatapia.dev";
    }
    return "";
  }

  function readCookie(name) {
    var all = document.cookie ? document.cookie.split(";") : [];
    var i, item, eq, key, raw;
    for (i = 0; i < all.length; i++) {
      item = all[i];
      while (item.charAt(0) === " ") item = item.slice(1);
      eq = item.indexOf("=");
      key = eq === -1 ? item : item.slice(0, eq);
      if (key !== name) continue;
      raw = eq === -1 ? "" : item.slice(eq + 1);
      try {
        return decodeURIComponent(raw);
      } catch (e) {
        return raw;
      }
    }
    return null;
  }

  function saved() {
    var fromCookie = readCookie(COOKIE);
    if (fromCookie === "dark" || fromCookie === "light" || fromCookie === "auto") return fromCookie;
    try {
      var stored = localStorage.getItem(STORAGE);
      if (stored === "dark" || stored === "light" || stored === "auto") return stored;
    } catch (e) {}
    var attr = document.documentElement.getAttribute("data-theme-choice");
    if (attr === "dark" || attr === "light" || attr === "auto") return attr;
    return null;
  }

  function deviceTheme() {
    var painted = document.documentElement.getAttribute("data-theme");
    if (painted === "dark" || painted === "light") return painted;
    try {
      if (window.matchMedia("(prefers-color-scheme: dark)").matches) return "dark";
    } catch (e) {}
    return "light";
  }

  function remember(picked) {
    try {
      localStorage.setItem(STORAGE, picked);
    } catch (e) {}
    var secure = location.protocol === "https:" ? "; Secure" : "";
    document.cookie =
      COOKIE +
      "=" +
      encodeURIComponent(picked) +
      "; Path=/; Max-Age=31536000; SameSite=Lax" +
      domain() +
      secure;
  }

  function label(picked) {
    return picked === "dark" ? "Switch to light theme" : "Switch to dark theme";
  }

  function applyTheme(theme, choice, store) {
    document.documentElement.setAttribute("data-theme", theme);
    document.documentElement.setAttribute("data-theme-choice", choice);
    if (store) remember(choice);
    var meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute("content", theme === "dark" ? "#0e1a24" : "#e7eef2");
    var btn = document.getElementById("theme-toggle");
    if (!btn) return;
    btn.setAttribute("aria-pressed", theme === "dark" ? "true" : "false");
    btn.setAttribute("aria-label", label(theme));
  }

  function showSaved() {
    var choice = saved();
    if (choice === "auto") {
      applyTheme(deviceTheme(), "auto", false);
      return;
    }
    applyTheme(choice === "dark" ? "dark" : "light", choice === "dark" ? "dark" : "light", false);
  }

  function bind() {
    var btn = document.getElementById("theme-toggle");
    if (!btn || btn.getAttribute("data-pill") === "true") return;
    btn.setAttribute("data-pill", "true");
    showSaved();
    btn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopImmediatePropagation();
      var showing = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
      var next = showing === "dark" ? "light" : "dark";
      applyTheme(next, next, true);
    });
  }

  bind();
  showSaved();
  // theme.js paints this same button on DOMContentLoaded. Correct the pill after that.
  function correctAfterKit() {
    window.setTimeout(showSaved, 0);
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", correctAfterKit);
  } else {
    correctAfterKit();
  }
})();
