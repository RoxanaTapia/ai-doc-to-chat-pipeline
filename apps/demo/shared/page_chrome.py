"""Shared, page chrome: paint the hero, privacy badge, booking line, case end, and footers."""

from __future__ import annotations

import base64
import html
from collections.abc import Mapping

import streamlit as st

from setup.session_keys import MESSAGES, PAGE_CHECKED
from shared.page_copy import (
    BOOKING_PAGE_URL,
    CASE_URL,
    CLIENT_COPY,
    PORTFOLIO_URL,
    PROGRESS_STEPS,
    booking_cta,
    hosted_model_menu,
    privacy_line_for_provider,
    progress_marks,
    should_show_booking,
    walkthrough_score,
)
from shared.theme import inject_theme


def render_client_hero(*, hide_sidebar: bool = True) -> None:
    """The stepper, then a calm scene with one small page drawing.

    Story: the visitor sees the four steps and the Friday NDA before any control.
    Steps: inject styles, paint the stepper, then the scene beside the drawing.
    Downstream: the viewer and the chat sit under this block.
    """
    _inject_demo_styles(hide_sidebar=hide_sidebar)
    render_progress()
    picture, words = st.columns([1, 2.4], gap="medium")
    with picture:
        st.markdown(_STORY_PICTURE, unsafe_allow_html=True)
    with words:
        st.markdown(
            f'<p class="app-hero__kicker">{html.escape(CLIENT_COPY["hero_kicker"])}</p>',
            unsafe_allow_html=True,
        )
        # st.title is the h1 the boot stylesheet waits for before it shows the chips.
        st.title(CLIENT_COPY["hero_title"])
        st.markdown(
            f'<p class="app-hero__lead">{html.escape(CLIENT_COPY["hero_lead"])}</p>',
            unsafe_allow_html=True,
        )


def render_progress() -> None:
    """Four labels that stay put. Checks and the highlight move.

    Story: the visitor can see the whole path without the page swapping.
    Steps: read what this session has done, then paint one list.
    Downstream: opening a cited page and asking the uncovered question update it.
    """
    # Step 1: marks from the transcript and the page the visitor opened.
    marks = progress_marks(
        st.session_state.get(MESSAGES),
        page_checked=bool(st.session_state.get(PAGE_CHECKED)),
    )
    items = []
    for label, mark in zip(PROGRESS_STEPS, marks, strict=True):
        items.append(f'<li class="app-step is-{mark}">{html.escape(label, quote=False)}</li>')
    st.markdown(
        f'<ol class="app-progress" aria-label="Progress">{"".join(items)}</ol>',
        unsafe_allow_html=True,
    )


_STORY_PICTURE = """
<div class="app-story-pic" aria-hidden="true">
  <svg viewBox="0 0 120 150" width="120" height="150">
    <rect x="8" y="6" width="104" height="138" rx="6" fill="#ffffff" stroke="#e4dbe8"/>
    <rect x="20" y="22" width="64" height="6" rx="2" fill="#d9cfe0"/>
    <rect x="20" y="36" width="80" height="4" rx="2" fill="#efe8f2"/>
    <rect x="20" y="46" width="72" height="4" rx="2" fill="#efe8f2"/>
    <rect x="18" y="60" width="84" height="22" rx="3" fill="#ffe9a8"/>
    <rect x="20" y="92" width="76" height="4" rx="2" fill="#efe8f2"/>
    <rect x="20" y="102" width="60" height="4" rx="2" fill="#efe8f2"/>
    <rect x="20" y="118" width="28" height="8" rx="2" fill="#f3e8f6"/>
  </svg>
</div>
"""


def _inject_demo_styles(*, hide_sidebar: bool) -> None:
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


def render_case_end(messages: list[dict] | None) -> None:
    """Close the sample story in the same block as the page links.

    Story: the walkthrough and the footer were two places for the same links.
    Steps: one section holds the tally and the footer, with Book a call once
    and Back to portfolio in that footer.
    Downstream: the footer painter skips itself once this section is on screen.
    """
    score = walkthrough_score(messages)
    if not score:
        return
    st.markdown(
        merged_walkthrough_html(score),
        unsafe_allow_html=True,
    )


def merged_walkthrough_html(score: str) -> str:
    """Walkthrough tally plus the kit footer. Book a call appears once."""
    safe_score = html.escape(score)
    footer = client_footer_html()
    portfolio = html.escape(PORTFOLIO_URL, quote=True)
    back = (
        f'<span aria-hidden="true">·</span>\n    <a href="{portfolio}">Back to portfolio</a>\n    '
    )
    footer = footer.replace("Book a call</a>\n", "Book a call</a>\n    " + back, 1)
    return (
        '<section class="app-end">'
        '<p class="app-end__kicker">Sample walkthrough</p>'
        f'<p class="app-end__score">{safe_score}</p>'
        f'<p class="app-end__invite">{html.escape(CLIENT_COPY["tour_invite"])}</p>'
        f"{footer}"
        "</section>"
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


def render_side_card() -> None:
    """A quiet card with one outline link to the existing booking page.

    Story: after the chat, one next step for the visitor's own documents.
    Steps: paint the sentence, then the link that the footer already uses.
    Downstream: Ask stays the only filled button.
    """
    # Step 1: the calendar link already used by the site footer.
    href = html.escape(BOOKING_PAGE_URL, quote=True)
    prompt = html.escape(CLIENT_COPY["side_card_prompt"])
    action = html.escape(CLIENT_COPY["side_card_action"])
    st.markdown(
        '<aside class="app-side-card">'
        f"<p>{prompt}</p>"
        f'<a class="app-side-card__link" href="{href}" target="_blank" '
        f'rel="noopener noreferrer">{action}</a>'
        "</aside>",
        unsafe_allow_html=True,
    )


def client_footer_html() -> str:
    """Kit footer. How it's built opens the case page."""
    portfolio = html.escape(PORTFOLIO_URL, quote=True)
    case = html.escape(CASE_URL, quote=True)
    booking = html.escape(BOOKING_PAGE_URL, quote=True)
    return f"""
<footer class="dk-footer">
  <div class="dk-footer-slot">
    <a href="{portfolio}">Built by Roxana Tapia</a>
    <span aria-hidden="true">&nbsp;·&nbsp;</span>
    <a href="{case}">How it's built</a>
    <span aria-hidden="true">&nbsp;·&nbsp;</span>
    <a class="app-footer-book" href="{booking}"
       target="_blank" rel="noopener noreferrer">Book a call</a>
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
