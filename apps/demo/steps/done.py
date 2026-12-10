"""The close. Book a call lives here, and in the footer."""

from __future__ import annotations

import html

import streamlit as st

from document.page import render_document
from setup.settings import DemoSettings
from shared.page_copy import BOOKING_PAGE_URL, CONTACT_EMAIL, PORTFOLIO_URL

from .actions import pin_actions
from .panes import render_split
from .state import DONE, reset_tour


def render_done_step(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """The left pane is three promises. The right pane is the contact close.

    Story: the visitor has seen the sample and can book a call or write.
    Steps: the gradient fills the pane, then the two columns.
    Downstream: the footer keeps the same booking link.
    """
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)

    def _body() -> None:
        st.markdown('<div class="app-close-fill" hidden></div>', unsafe_allow_html=True)
        _paint_card()

    def _actions() -> None:
        st.button("↺ Restart tour", key="tour_restart_btn", on_click=reset_tour)
        pin_actions(DONE)

    render_split(_body, _actions, benefits=True)
    with st.container(key="tour_prep"):
        render_document(settings=settings, show_sidebar=show_sidebar)


def _paint_card() -> None:
    """Two columns on the gradient. Each field is its own filled box."""
    booking = html.escape(BOOKING_PAGE_URL, quote=True)
    portfolio = html.escape(PORTFOLIO_URL, quote=True)
    email = html.escape(CONTACT_EMAIL, quote=True)
    st.markdown(
        '<aside class="app-close">'
        '<p class="app-close__eye">Curious?</p>'
        '<span class="app-close__eye-rule" aria-hidden="true"></span>'
        "<h2>Want this for your documents?</h2>"
        "<p>A short call is enough to see if this fits the files you already have.</p>"
        '<div class="app-close__actions">'
        f'<a class="app-close__book" href="{booking}" target="_blank" '
        'rel="noopener noreferrer">'
        '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">'
        '<rect x="4" y="5.5" width="16" height="14" rx="2" fill="none" '
        'stroke="currentColor" stroke-width="1.6"/>'
        '<path d="M4 9.5h16M8 3.8v3.2M16 3.8v3.2" fill="none" '
        'stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>'
        "</svg>Book a call</a>"
        f'<a class="app-close__work" href="{portfolio}">See my work'
        '<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true">'
        '<path d="M7 17 17 7M9 7h8v8" fill="none" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
        "</svg></a>"
        "</div>"
        f'<form class="app-close__form" data-close-form data-mail="{email}" novalidate>'
        '<label class="app-close__field"><span>Name</span>'
        '<input name="name" autocomplete="name" placeholder="Your name"></label>'
        '<label class="app-close__field"><span>Email</span>'
        '<input name="email" type="email" autocomplete="email" '
        'placeholder="you@company.com"></label>'
        '<label class="app-close__field"><span>Message</span>'
        '<textarea name="message" rows="2" '
        'placeholder="What would you like to do with your documents?"></textarea></label>'
        '<p class="app-close__hint" hidden>Add your name, email, and a message.</p>'
        '<button class="app-close__send" type="submit">Send →</button>'
        "</form>"
        '<p class="app-close__trust">'
        '<svg viewBox="0 0 24 24" width="15" height="15" aria-hidden="true">'
        '<path fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" '
        'd="M12 3.5 18.5 6v5.2c0 3.6-2.6 6.4-6.5 8.3-3.9-1.9-6.5-4.7-6.5-8.3V6L12 3.5z"/>'
        '<path fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" '
        'stroke-linejoin="round" d="M8.8 12.1 11 14.2 15.3 9.6"/>'
        "</svg>"
        "<span>Your message goes straight to my inbox.</span>"
        "</p>"
        "</aside>",
        unsafe_allow_html=True,
    )
