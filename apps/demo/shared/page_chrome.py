"""Shared, page chrome: paint the hero, privacy badge, booking line, case end, and footers."""

from __future__ import annotations

import html
from collections.abc import Mapping

import streamlit as st

from shared.page_copy import (
    BOOKING_PAGE_URL,
    CASE_URL,
    CLIENT_COPY,
    HERO_STEPS,
    PORTFOLIO_URL,
    booking_cta,
    hosted_model_menu,
    privacy_badge_for_provider,
    privacy_line_for_provider,
    should_show_booking,
    walkthrough_score,
)
from shared.theme import inject_theme


def render_client_hero(*, hide_sidebar: bool = True) -> None:
    """Title, the sample line, and three steps on one row.

    Story: a first visit should say what the demo does, without a signing story.
    Steps: inject styles, paint the title and lead, then the step strip.
    Downstream: the document chip sits under this block.
    """
    _inject_demo_styles(hide_sidebar=hide_sidebar)
    st.title(CLIENT_COPY["hero_title"])
    st.markdown(
        f'<p class="app-hero__lead">{html.escape(CLIENT_COPY["hero_lead"])}</p>',
        unsafe_allow_html=True,
    )
    # Step 1: three short steps, one row.
    steps = "".join(
        f'<li class="app-steps__item"><span class="app-steps__n" aria-hidden="true">{index}</span>'
        f"{html.escape(CLIENT_COPY[key])}</li>"
        for index, key in enumerate(HERO_STEPS, start=1)
    )
    st.markdown(f'<ol class="app-steps">{steps}</ol>', unsafe_allow_html=True)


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


def render_privacy_badge(provider: str) -> None:
    """Small Privacy link. Above 40rem the note overlays; CSS clears the row."""
    line = html.escape(privacy_line_for_provider(provider))
    label = html.escape(privacy_badge_for_provider(provider))
    st.markdown(
        f"""
        <details class="app-lock">
          <summary>
            <span class="app-lock__icon" aria-hidden="true">
              <svg viewBox="0 0 16 16" width="12" height="12">
                <path fill="currentColor"
                  d="M8 1.3A3.2 3.2 0 0 0 4.8 4.5V6H4a1 1 0 0 0-1 1v6a1 1 0 0 0 1
                  1h8a1 1 0 0 0 1-1V7a1 1 0 0 0-1-1h-.8V4.5A3.2 3.2 0 0 0 8 1.3zm1.6
                  4.7H6.4V4.5a1.6 1.6 0 1 1 3.2 0V6z"/>
              </svg>
            </span>
            {label}
          </summary>
          <p class="app-lock__line">{line}</p>
        </details>
        """,
        unsafe_allow_html=True,
    )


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

    Once the sample walkthrough is on screen, those links live in that block.
    The model name stays on the question pill, not here.
    """
    from setup.session_keys import MESSAGES
    from shared.page_copy import walkthrough_tally

    if walkthrough_tally(st.session_state.get(MESSAGES)):
        return
    st.markdown(client_footer_html(), unsafe_allow_html=True)


def client_footer_html() -> str:
    """Kit footer. How it's built opens the case page."""
    portfolio = html.escape(PORTFOLIO_URL, quote=True)
    case = html.escape(CASE_URL, quote=True)
    booking = html.escape(BOOKING_PAGE_URL, quote=True)
    return f"""
<footer class="dk-footer">
  <div class="dk-footer-slot">
    <a href="{portfolio}">Built by Roxana Tapia</a>
    <span aria-hidden="true">·</span>
    <a href="{case}">How it's built</a>
    <span aria-hidden="true">·</span>
    <a href="{booking}" target="_blank" rel="noopener noreferrer">Book a call</a>
  </div>
</footer>
"""


def model_pill_html(provider: str) -> str:
    """Display-only pill. The other names are text, not links.

    Story: the visitor can see which hosted AI is in use.
    Steps: read the menu, escape every name, paint a summary and a static list.
    Downstream: the ask box places this above the question field.
    """
    # Step 1: names only. This menu does not switch the provider.
    menu = hosted_model_menu(provider)
    current = html.escape(str(menu["current"]))
    heading = html.escape(str(menu["heading"]))
    others = "".join(
        f'<p class="app-model__option">{html.escape(str(name))}</p>' for name in menu["others"]
    )
    # Step 2: one summary the visitor can open. The options have no href.
    return f"""
<details class="app-model">
  <summary>{current}</summary>
  <div class="app-model__menu">
    <p class="app-model__heading">{heading}</p>
    {others}
  </div>
</details>
"""
