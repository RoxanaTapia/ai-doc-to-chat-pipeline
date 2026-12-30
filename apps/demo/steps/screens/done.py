"""The close. Book a call lives here, and in the footer."""

from __future__ import annotations

import html

import streamlit as st

from document.page import render_document
from setup.session_keys import BENEFITS_PLAYED
from setup.settings import DemoSettings
from shared.page_copy import BOOKING_PAGE_URL, CONTACT_EMAIL, PORTFOLIO_URL
from steps.screens.benefits import render_benefits
from steps.tour.actions import pin_actions
from steps.tour.markers import mark_later_step
from steps.tour.panes import render_split
from steps.tour.state import DONE, reset_tour


def render_done_step(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """The left pane is three promises. The right pane is the contact close.

    Story: the visitor has seen the sample and can book a call or write.
    Steps: mark the later step, read the fade, paint the two panes, then keep the document ready.
    Downstream: the footer keeps the same booking link.
    """
    # Step 1: the later-step mark.
    mark_later_step()
    # Step 2: read before the left card sets the flag, so both panes fade on the first open.
    play = _close_fade_plays()
    # Step 3: the promises on the left, the close card on the right.
    _paint_close(play=play)
    # Step 4: the document stays ready under the close.
    _prep_document(settings=settings, show_sidebar=show_sidebar)


def _close_fade_plays() -> bool:
    """True on the first open of Done in this visit."""
    return not st.session_state.get(BENEFITS_PLAYED)


def _paint_close(*, play: bool) -> None:
    """The two close panes. Restart tour sits with the pinned actions."""

    def _body() -> None:
        st.markdown('<div class="app-close-fill" hidden></div>', unsafe_allow_html=True)
        _paint_card(play=play)

    render_split(_body, _close_actions, paint_left=render_benefits)


def _close_actions() -> None:
    """Restart tour, then the hidden step buttons."""
    st.button("↺ Restart tour", key="tour_restart_btn", on_click=reset_tour)
    pin_actions(DONE)


def _prep_document(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """Keep the document ready under the close, in the same hidden prep container."""
    with st.container(key="tour_prep"):
        render_document(settings=settings, show_sidebar=show_sidebar)


def _paint_card(*, play: bool) -> None:
    """Two columns on the gradient. Each field is its own filled box."""
    booking = html.escape(BOOKING_PAGE_URL, quote=True)
    portfolio = html.escape(PORTFOLIO_URL, quote=True)
    email = html.escape(CONTACT_EMAIL, quote=True)
    motion = " app-close--play" if play else ""
    st.markdown(
        f'<aside class="app-close{motion}">'
        '<p class="app-close__eye">Curious?</p>'
        '<span class="app-close__eye-rule" aria-hidden="true"></span>'
        "<h2>Want this for<br>your documents?</h2>"
        "<p>A short call is enough to see if this fits the files you already have.</p>"
        f"{_close_links(booking, portfolio)}"
        f"{_close_form(email)}"
        f"{_close_trust()}"
        "</aside>",
        unsafe_allow_html=True,
    )


def _close_links(booking: str, portfolio: str) -> str:
    """Book a call, then the portfolio link."""
    return (
        '<div class="app-close__actions">'
        f'<a class="app-close__book" href="{booking}" target="_blank" '
        'rel="noopener noreferrer">'
        '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M8 2v4"/><path d="M16 2v4"/>'
        '<rect width="18" height="18" x="3" y="4" rx="2"/>'
        '<path d="M3 10h18"/>'
        "</svg>Book a call</a>"
        f'<a class="app-close__work" href="{portfolio}">See my work'
        '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M7 7h10v10"/><path d="M7 17 17 7"/>'
        "</svg></a>"
        "</div>"
    )


def _close_form(email: str) -> str:
    """Name, email, and a message. The page script sends the mail."""
    return (
        f'<form class="app-close__form" data-close-form data-mail="{email}" novalidate>'
        '<label class="app-close__field"><span>Name</span>'
        '<input name="name" autocomplete="name" placeholder="Your name"></label>'
        '<label class="app-close__field"><span>Email</span>'
        '<input name="email" type="email" autocomplete="email" '
        'placeholder="you@company.com"></label>'
        '<label class="app-close__field"><span>Message</span>'
        '<textarea name="message" rows="3" '
        'placeholder="What would you like to do with your documents?"></textarea></label>'
        '<p class="app-close__hint" hidden>Add your name, email, and a message.</p>'
        '<button class="app-close__send" type="submit">Send →</button>'
        "</form>"
    )


def _close_trust() -> str:
    """The line under the form."""
    return (
        '<p class="app-close__trust">'
        '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6'
        "a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0"
        'C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>'
        '<path d="m9 12 2 2 4-4"/>'
        "</svg>"
        "<span>Your message goes straight to my inbox.</span>"
        "</p>"
    )
