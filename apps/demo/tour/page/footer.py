"""Tour, chrome: privacy, booking, and the footer."""

from __future__ import annotations

import base64
import html
from collections.abc import Mapping

import streamlit as st

from tour.copy.pick_sentence import hosted_model_menu, privacy_line_for_provider
from tour.copy.sentences import (
    BOOKING_PAGE_URL,
    CASE_URL,
    CLIENT_COPY,
    PORTFOLIO_URL,
)
from tour.style import inject_theme


def inject_demo_styles() -> None:
    """Load the shared theme and ask-pending client before the hero paints."""
    inject_theme(busy_label=CLIENT_COPY["doc_answering"])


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


def render_client_footer() -> None:
    """Three footer links. Privacy sits beside the question, not here."""
    paint_client_footer()


def paint_client_footer() -> None:
    """Kit footer for the visitor page.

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
