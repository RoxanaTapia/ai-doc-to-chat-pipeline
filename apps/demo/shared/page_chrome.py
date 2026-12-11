"""Shared, page chrome: privacy, booking, and the footer."""

from __future__ import annotations

import base64
import html
from collections.abc import Mapping

import streamlit as st

from shared.page_copy import (
    BOOKING_PAGE_URL,
    CASE_URL,
    CLIENT_COPY,
    PORTFOLIO_URL,
    booking_cta,
    hosted_model_menu,
    privacy_line_for_provider,
    should_show_booking,
)
from shared.theme import inject_theme


def inject_demo_styles(*, hide_sidebar: bool) -> None:
    """Load the shared theme and ask-pending client before the hero paints."""
    inject_theme(hide_sidebar=hide_sidebar, busy_label=CLIENT_COPY["doc_answering"])


def request_is_operator(headers: Mapping[str, str] | None = None) -> bool:
    """True when the edge sent X-Ops-Ok on this session.

    Presence is enough, including an empty value. The same header turns
    Back to portfolio into Log out on the document.
    """
    if headers is None:
        headers = st.context.headers
    return any(str(key).lower() == "x-ops-ok" for key in headers)


def render_privacy_badge(provider: str, *, label: str | None = None) -> None:
    """A text link. The note opens in a dialog so the page does not move.

    Story: the line sits under the question and does not push the page.
    Steps: offer the line, and open the dialog only after it is pressed.
    Downstream: the ask step and Your turn call this.
    """
    # Step 1: the line. It is a real action, so it may show a pointer.
    if st.button(label or "Privacy", key="privacy_open"):
        _privacy_dialog(privacy_line_for_provider(provider))


@st.dialog("Privacy")
def _privacy_dialog(line: str) -> None:
    """The privacy note, over the page."""
    st.write(line)


def render_booking_cta(url: str | None = None) -> None:
    """One next-step line. Hidden entirely when DEMO_BOOKING_URL is blank."""
    if not should_show_booking(url):
        return
    cta = booking_cta(url)
    prompt = html.escape(str(cta["prompt"]))
    action = html.escape(str(cta["action"]))
    href = cta["href"]
    if not href:
        return
    safe_href = html.escape(href, quote=True)
    action_html = (
        f'<a class="app-booking__link" href="{safe_href}" '
        f'target="_blank" rel="noopener noreferrer">{action}</a>'
    )
    st.markdown(
        f'<p class="app-booking">{prompt} {action_html}</p>',
        unsafe_allow_html=True,
    )


def render_sidebar_pitch() -> None:
    """Developer-only how-to. Client mode has no sidebar."""
    st.sidebar.markdown(
        """
        <div class="app-sidebar-block">
          <p class="app-sidebar-pitch">
            Private PDF Q&amp;A with <strong>page sources</strong> you can check.
            The sample NDA loads on open.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_footer(*, generator_label: str, github_url: str) -> None:
    """Model caption and GitHub sit at the bottom, after developer controls."""
    st.sidebar.markdown(
        f"""
        <div class="app-sidebar-footer">
          <p class="app-sidebar-model">{html.escape(generator_label)}</p>
          <a class="app-sidebar-github"
             href="{html.escape(github_url, quote=True)}"
             target="_blank"
             rel="noopener noreferrer"
             aria-label="Project on GitHub"
             title="Project on GitHub">
            <svg viewBox="0 0 16 16" width="18" height="18" aria-hidden="true">
              <path fill="currentColor"
                d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38
                0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13
                -.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07
                -.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08
                -.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2
                .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15
                0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0
                .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z"/>
            </svg>
          </a>
        </div>
        """,
        unsafe_allow_html=True,
    )


def paint_client_footer() -> None:
    """Kit footer when the sidebar is hidden.

    Story: the site footer stays, and Privacy lives in that row.
    Steps: paint the links. The privacy control is painted beside them.
    Downstream: opening Privacy uses a dialog, so the page does not grow.
    """
    st.markdown(client_footer_html(), unsafe_allow_html=True)


def client_footer_html() -> str:
    """Kit footer. How it's built opens the case page."""
    portfolio = html.escape(PORTFOLIO_URL, quote=True)
    case = html.escape(CASE_URL, quote=True)
    booking = html.escape(BOOKING_PAGE_URL, quote=True)
    heart = (
        '<svg class="dk-heart" viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">'
        '<path fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" '
        'd="M12 19.2s-6.4-4-6.4-8.1A3.5 3.5 0 0 1 12 8.2a3.5 3.5 0 0 1 6.4 2.9'
        'c0 4.1-6.4 8.1-6.4 8.1z"/>'
        "</svg>"
    )
    return f"""
<footer class="dk-footer">
  <div class="dk-footer-slot">
    <div class="dk-footer-links">
      <a href="{portfolio}">Built by Roxana Tapia</a>
      <span class="dk-dot" aria-hidden="true"></span>
      <a href="{case}">How it's built</a>
      <span class="dk-dot" aria-hidden="true"></span>
      <a class="app-footer-book" href="{booking}"
         target="_blank" rel="noopener noreferrer">Book a call</a>
    </div>
    <p class="dk-footer-care">{heart}<span>Made with care</span></p>
  </div>
</footer>
"""


def model_menu_html(provider: str) -> str:
    """A dropdown beside Ask. Only Claude can be chosen.

    Story: the visitor sees the model the way a composer shows it.
    Steps: select Claude, and grey the other names with the project note.
    Downstream: this select does not change the provider.
    """
    # Step 1: names only. Disabled options cannot switch the model.
    menu = hosted_model_menu(provider)
    current = html.escape(str(menu["current"]))
    note = html.escape(CLIENT_COPY["model_note"])
    others = "".join(
        f"<option disabled>{html.escape(str(name))} · {note}</option>" for name in menu["others"]
    )
    return (
        '<label class="app-model">'
        '<select class="app-model__select" aria-label="Model">'
        f"<option selected>{current}</option>"
        f"{others}</select></label>"
    )


def open_pdf_anchor(pdf_bytes: bytes, label: str) -> str:
    """A text link that opens this PDF in a new tab."""
    encoded = base64.b64encode(pdf_bytes).decode("ascii")
    safe = html.escape(label)
    return (
        f'<a class="app-pdf-open" href="data:application/pdf;base64,{encoded}" '
        f'target="_blank" rel="noopener noreferrer">{safe}</a>'
    )
