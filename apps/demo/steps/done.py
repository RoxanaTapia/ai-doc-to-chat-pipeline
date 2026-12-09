"""The close. Book a call lives here, and in the footer."""

from __future__ import annotations

import html

import streamlit as st

from document.page import render_document
from setup.settings import DemoSettings
from shared.page_copy import BOOKING_PAGE_URL, CONTACT_EMAIL, PORTFOLIO_URL

from .actions import pin_actions, render_start_over
from .panes import render_split
from .state import DONE


def render_done_step(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """The document stays. The right pane is the contact close.

    Story: the visitor has seen the sample and can book a call or write.
    Steps: the gradient fills the pane, then the form and Start over.
    Downstream: the footer keeps the same booking link.
    """
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)

    def _body() -> None:
        st.markdown('<div class="app-close-fill" hidden></div>', unsafe_allow_html=True)
        _paint_intro()
        book, again = st.columns([1.15, 1], gap="small")
        with book:
            _paint_book()
        with again:
            render_start_over(show=True)
        _paint_form()

    render_split(_body, lambda: pin_actions(DONE))
    with st.container(key="tour_prep"):
        render_document(settings=settings, show_sidebar=show_sidebar)


def _paint_intro() -> None:
    """The short close, before the two actions."""
    st.markdown(
        '<aside class="app-close">'
        '<p class="app-close__eye">Curious?</p>'
        "<h2>Want this for your documents?</h2>"
        "<p>A short call is enough to see if this fits the files you already have.</p>"
        "</aside>",
        unsafe_allow_html=True,
    )


def _paint_book() -> None:
    """The primary pill. Start over sits in the column beside it."""
    booking = html.escape(BOOKING_PAGE_URL, quote=True)
    st.markdown(
        f'<a class="app-close__book" href="{booking}" target="_blank" '
        'rel="noopener noreferrer">Book a call</a>',
        unsafe_allow_html=True,
    )


def _paint_form() -> None:
    """See my work, then a mailto form. Send does not call a server."""
    portfolio = html.escape(PORTFOLIO_URL, quote=True)
    email = html.escape(CONTACT_EMAIL, quote=True)
    st.markdown(
        '<div class="app-close app-close__rest">'
        f'<a class="app-close__work" href="{portfolio}">See my work</a>'
        f'<form class="app-close__form" data-close-form data-mail="{email}" novalidate>'
        '<label class="app-close__field"><span>Name</span>'
        '<input name="name" autocomplete="name"></label>'
        '<label class="app-close__field"><span>Email</span>'
        '<input name="email" type="email" autocomplete="email"></label>'
        '<label class="app-close__field"><span>Message</span>'
        '<textarea name="message" rows="3"></textarea></label>'
        '<p class="app-close__hint" hidden>Add your name, email, and a message.</p>'
        '<button class="app-close__send" type="submit">Send</button>'
        "</form>"
        '<p class="app-close__or">or copy the address</p>'
        '<p class="app-close__mail">'
        f"<span>{email}</span>"
        f'<button type="button" data-copy-email="{email}">Copy</button>'
        "</p>"
        "</div>",
        unsafe_allow_html=True,
    )
