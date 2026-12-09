"""Step 6: the close. Book a call lives here, and in the footer."""

from __future__ import annotations

import html

import streamlit as st

from document.page import render_document
from setup.settings import DemoSettings
from shared.page_copy import BOOKING_PAGE_URL, CONTACT_EMAIL, PORTFOLIO_URL

from .panes import render_split


def render_done_step(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """The document stays. The right card is the contact close.

    Story: the visitor has seen the sample and can book a call.
    Steps: one gradient card, a booking pill, the portfolio, and the email.
    Downstream: the footer keeps the same booking link.
    """
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)
    with st.container(key="tour_prep"):
        render_document(settings=settings, show_sidebar=show_sidebar)

    def _body() -> None:
        _paint_close()

    render_split(_body)


def _paint_close() -> None:
    """Navy to teal, with the three ways to get in touch."""
    booking = html.escape(BOOKING_PAGE_URL, quote=True)
    portfolio = html.escape(PORTFOLIO_URL, quote=True)
    email = html.escape(CONTACT_EMAIL, quote=True)
    st.markdown(
        '<aside class="app-close">'
        '<p class="app-close__eye">Curious?</p>'
        "<h2>Want this for your documents?</h2>"
        "<p>A short call is enough to see if this fits the files you already have.</p>"
        f'<a class="app-close__book" href="{booking}" target="_blank" '
        'rel="noopener noreferrer">Book a call</a>'
        f'<a class="app-close__work" href="{portfolio}">See my work</a>'
        '<p class="app-close__write">Write to me</p>'
        '<p class="app-close__mail">'
        f'<a href="mailto:{email}">{email}</a>'
        f'<button type="button" data-copy-email="{email}">Copy</button>'
        "</p>"
        "</aside>",
        unsafe_allow_html=True,
    )
