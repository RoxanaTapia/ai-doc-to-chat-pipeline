"""The close. Book a call lives here, and in the footer."""

from __future__ import annotations

import html

import streamlit as st

from pdf.pdf_panel import render_document
from setup.session import BENEFITS_PLAYED
from setup.settings import DemoSettings, IndexSettings
from tour.copy.sentences import BOOKING_PAGE_URL, CONTACT_EMAIL, PORTFOLIO_URL
from tour.page.actions import pin_actions
from tour.page.markers import mark_later_step
from tour.page.panes import render_split
from tour.page.state import DONE, reset_tour


def render_done_step(*, settings: DemoSettings) -> None:
    """The left pane is three promises. The right pane is the contact close.

    Story: the visitor has seen the sample and can book a call or write.
    Steps: mark the later step, paint the two panes, then keep the document ready.
    Downstream: the footer keeps the same booking link.
    """
    # Step 1: the later-step mark.
    mark_later_step()
    # Step 2: the promises on the left, the close card on the right.
    _paint_close()
    # Step 3: the document stays ready under the close.
    _prep_document(index=settings.index)


def _paint_close() -> None:
    """The two close panes. Restart tour sits with the pinned actions."""
    # Read before the left card sets the flag, so both panes fade on the first open.
    play = not st.session_state.get(BENEFITS_PLAYED)

    def _body() -> None:
        st.markdown('<div class="app-close-fill" hidden></div>', unsafe_allow_html=True)
        _paint_card(play=play)

    render_split(_body, _close_actions, paint_left=render_benefits)


def _close_actions() -> None:
    """Restart tour, then the hidden step buttons."""
    st.button("↺ Restart tour", key="tour_restart_btn", on_click=reset_tour)
    pin_actions(DONE)


def _prep_document(*, index: IndexSettings) -> None:
    """Keep the document ready under the close, in the same hidden prep container."""
    with st.container(key="tour_prep"):
        render_document(index=index)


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


def render_benefits() -> None:
    """The left pane on Done. The fade plays once each time the visitor opens this step.

    Story: four promises sit beside the close card.
    Steps: remember that the fade has played, then paint the list.
    Downstream: the close card reads the same flag before this pane sets it.
    """
    # Step 1: the fade plays once each time this step opens.
    motion = _benefits_motion()
    # Step 2: the four promises.
    st.markdown(_benefits_html(motion), unsafe_allow_html=True)


def _benefits_motion() -> str:
    """The play class on the first open. Later opens stay still."""
    play = not st.session_state.get(BENEFITS_PLAYED)
    st.session_state[BENEFITS_PLAYED] = True
    return " app-benefits--play" if play else ""


def _benefits_html(motion: str) -> str:
    """The four promises. The HTML stays exact."""
    return f"""
<div class="app-pane" hidden></div>
<div class="app-benefits{motion}">
  <h2 class="app-benefits__headline">What you saw, and the engine behind it</h2>
  <span class="app-benefits__rule" aria-hidden="true"></span>
  <p class="app-benefits__sub">Four things this walkthrough is built on.</p>
  <ul class="app-benefits__list">
    <li>
      <span class="app-guide__tile" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor"
          stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6
            a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0
            C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>
          <path d="m9 12 2 2 4-4"/>
        </svg>
      </span>
      <span class="app-benefits__copy">
        <strong>Private by design</strong>
        <span>Only the passages needed for an answer are sent to the AI model.</span>
      </span>
    </li>
    <li class="app-benefits__sep" aria-hidden="true"></li>
    <li>
      <span class="app-guide__tile" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor"
          stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M14 2v4a2 2 0 0 0 2 2h4"/>
          <path d="M4.268 21a2 2 0 0 0 1.727 1H18a2 2 0 0 0 2-2V7l-5-5H6a2 2 0 0 0-2 2v3"/>
          <path d="m9 18-1.5-1.5"/>
          <circle cx="5" cy="14" r="3"/>
        </svg>
      </span>
      <span class="app-benefits__copy">
        <strong>Answers with the page</strong>
        <span>Every answer points to the page and section, so you can check it.</span>
      </span>
    </li>
    <li class="app-benefits__sep" aria-hidden="true"></li>
    <li>
      <span class="app-guide__tile" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor"
          stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M12 5a3 3 0 1 0-5.997.125 4 4 0 0 0-2.526 5.77
            4 4 0 0 0 .556 6.588A4 4 0 1 0 12 18Z"/>
          <path d="M12 5a3 3 0 1 1 5.997.125 4 4 0 0 1 2.526 5.77
            4 4 0 0 1-.556 6.588A4 4 0 1 1 12 18Z"/>
          <path d="M15 13a4.5 4.5 0 0 1-3-4 4.5 4.5 0 0 1-3 4"/>
          <path d="M17.599 6.5a3 3 0 0 0 .399-1.375"/>
          <path d="M6.003 5.125A3 3 0 0 0 6.401 6.5"/>
          <path d="M3.477 10.896a4 4 0 0 1 .585-.396"/>
          <path d="M19.938 10.5a4 4 0 0 1 .585.396"/>
          <path d="M6 18a4 4 0 0 1-1.967-.516"/>
          <path d="M19.967 17.484A4 4 0 0 1 18 18"/>
        </svg>
      </span>
      <span class="app-benefits__copy">
        <strong>Your choice of model</strong>
        <span>Claude by default. OpenAI or Grok on request.</span>
      </span>
    </li>
    <li class="app-benefits__sep" aria-hidden="true"></li>
    <li>
      <span class="app-guide__tile" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor"
          stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M3 7V5a2 2 0 0 1 2-2h2"/>
          <path d="M17 3h2a2 2 0 0 1 2 2v2"/>
          <path d="M21 17v2a2 2 0 0 1-2 2h-2"/>
          <path d="M7 21H5a2 2 0 0 1-2-2v-2"/>
          <circle cx="12" cy="12" r="3"/>
          <path d="m16 16-1.9-1.9"/>
        </svg>
      </span>
      <span class="app-benefits__copy">
        <strong>Own search engine</strong>
        <span>Keyword and meaning search combined, built for your documents.</span>
      </span>
    </li>
  </ul>
  <p class="app-benefits__foot">
    <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor"
      stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6
        a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0
        C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>
      <path d="m9 12 2 2 4-4"/>
    </svg>
    <span>
      <strong>Built with care. Designed for trust.</strong>
      <span>Your documents, your rules.</span>
    </span>
  </p>
</div>
"""
