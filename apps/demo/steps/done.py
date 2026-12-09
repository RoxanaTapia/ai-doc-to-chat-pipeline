"""The close. Book a call lives here, and in the footer."""

from __future__ import annotations

import html

import streamlit as st

from document.page import render_document
from setup.settings import DemoSettings
from shared.page_copy import BOOKING_PAGE_URL, CONTACT_EMAIL, PORTFOLIO_URL

from .actions import pin_actions
from .panes import render_split
from .state import DONE


def render_done_step(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """The left pane is the summary. The right pane is the contact close.

    Story: the visitor has seen the sample and can book a call or write.
    Steps: the gradient fills the pane, then the actions and the form.
    Downstream: the footer keeps the same booking link.
    """
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)

    def _body() -> None:
        st.markdown('<div class="app-close-fill" hidden></div>', unsafe_allow_html=True)
        _paint_card()

    render_split(_body, lambda: pin_actions(DONE), benefits=True)
    with st.container(key="tour_prep"):
        render_document(settings=settings, show_sidebar=show_sidebar)


def _paint_card() -> None:
    """Eyebrow, actions, then the white form. Nothing is pinned to the bottom."""
    booking = html.escape(BOOKING_PAGE_URL, quote=True)
    portfolio = html.escape(PORTFOLIO_URL, quote=True)
    email = html.escape(CONTACT_EMAIL, quote=True)
    st.markdown(
        '<aside class="app-close">'
        '<p class="app-close__eye">Curious?</p>'
        "<h2>Want this for your documents?</h2>"
        "<p>A short call is enough to see if this fits the files you already have.</p>"
        '<div class="app-close__actions">'
        f'<a class="app-close__book" href="{booking}" target="_blank" '
        'rel="noopener noreferrer">Book a call</a>'
        f'<a class="app-close__work" href="{portfolio}">See my work</a>'
        "</div>"
        '<div class="app-close__panel">'
        f'<form class="app-close__form" data-close-form data-mail="{email}" novalidate>'
        '<div class="app-close__row">'
        '<label class="app-close__field"><span>Name</span>'
        '<input name="name" autocomplete="name"></label>'
        '<label class="app-close__field"><span>Email</span>'
        '<input name="email" type="email" autocomplete="email"></label>'
        "</div>"
        '<label class="app-close__field"><span>Message</span>'
        '<textarea name="message" rows="3"></textarea></label>'
        '<p class="app-close__hint" hidden>Add your name, email, and a message.</p>'
        '<button class="app-close__send" type="submit">Send</button>'
        "</form>"
        "</div>"
        '<p class="app-close__or">or copy the address</p>'
        '<p class="app-close__mail">'
        f"<span>{email}</span>"
        f'<button type="button" data-copy-email="{email}">Copy</button>'
        "</p>"
        "</aside>",
        unsafe_allow_html=True,
    )
