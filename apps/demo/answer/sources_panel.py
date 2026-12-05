"""Phase D, answer: one answer card with its source chips and the highlighted page."""

from __future__ import annotations

import html
import re

import streamlit as st

from ai_doc.rag.citations import INSUFFICIENT_CONTEXT_ANSWER, is_insufficient_answer
from answer.answer_text import display_answer_parts
from answer.timing import _answer_timing_line, _live_timing_html
from document.preview import highlight_top_ratio, render_highlighted_page
from setup.session_keys import OPEN_PAGE_PREVIEW
from shared.page_copy import checked_all_pages_note

_SECTION_IN_PREVIEW_RE = re.compile(r"(?i)\bsection\s+(\d+)\b")
_SKIP_SECTION_TITLES = frozenset({"preamble", "notes", "section"})


def _render_answer_card(
    *,
    question: str,
    answer: str,
    sources: list[dict] | None,
    refusal: bool | None = None,
    expanded: bool = False,
    timing: dict[str, float] | None = None,
    developer_mode: bool = False,
    page_count: int = 0,
    any_blank_pages: bool = False,
    pdf_bytes: bytes | None = None,
    card_key: str = "0",
) -> None:
    """Muted question, one-line headline, page badge, or a calm refusal."""
    is_refusal = bool(refusal) or is_insufficient_answer(answer, question)
    marker = "app-answer-card--refusal" if is_refusal else "app-answer-card"
    card_kind = "refusal_card" if is_refusal else "answer_card"
    with st.container(key=f"{card_kind}_{card_key}"):
        st.markdown(
            f'<p class="app-answer-q {marker}">{html.escape(question)}</p>',
            unsafe_allow_html=True,
        )
        if is_refusal:
            _paint_refusal_body(
                question=question,
                page_count=page_count,
                any_blank_pages=any_blank_pages,
            )
        else:
            _paint_answer_body(
                question=question,
                answer=answer,
                sources=sources,
                expanded=expanded,
                timing=timing,
                developer_mode=developer_mode,
                pdf_bytes=pdf_bytes,
                card_key=card_key,
            )


def _paint_refusal_body(*, question: str, page_count: int, any_blank_pages: bool) -> None:
    """The calm refusal, the pages it searched, and the live timing line."""
    st.markdown(
        f'<p class="app-answer-headline">{html.escape(INSUFFICIENT_CONTEXT_ANSWER)}</p>',
        unsafe_allow_html=True,
    )
    note = checked_all_pages_note(page_count, any_blank=any_blank_pages)
    st.markdown(
        f'<p class="app-no-sources">{html.escape(note)}</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        _live_timing_html(question),
        unsafe_allow_html=True,
    )


def _paint_answer_body(
    *,
    question: str,
    answer: str,
    sources: list[dict] | None,
    expanded: bool,
    timing: dict[str, float] | None,
    developer_mode: bool,
    pdf_bytes: bytes | None,
    card_key: str,
) -> None:
    """Headline, escaped body with its timing line, then the source chips."""
    quote = (sources[0].get("preview") if sources else "") or ""
    headline, body = display_answer_parts(answer, quote)
    # Escape body + timing in one markdown call so the timing line cannot
    # paint a frame after the body. Markup from the model/PDF cannot inject.
    timing_line = _answer_timing_line(timing, developer_mode=developer_mode)
    if headline:
        st.markdown(
            f'<p class="app-answer-headline">{html.escape(headline)}</p>',
            unsafe_allow_html=True,
        )
    body_parts: list[str] = []
    if body:
        body_parts.append(html.escape(body))
    if timing_line and developer_mode:
        body_parts.append(f'<p class="app-timing">{html.escape(timing_line)}</p>')
    elif timing_line:
        body_parts.append(_live_timing_html(question, timing_line))
    else:
        body_parts.append(_live_timing_html(question))
    if body_parts:
        st.markdown("\n\n".join(body_parts), unsafe_allow_html=True)
    if sources:
        _render_inline_sources(
            sources,
            expanded=expanded,
            pdf_bytes=pdf_bytes,
            card_key=card_key,
        )


def _render_inline_sources(
    sources: list[dict],
    *,
    expanded: bool,
    pdf_bytes: bytes | None = None,
    card_key: str = "0",
) -> None:
    """Source chip and quote. The chip opens the highlighted page."""
    if not sources:
        return
    visible = sources if expanded else sources[:1]
    for source_idx, source in enumerate(visible):
        preview = html.escape(source.get("preview") or "")
        _render_page_preview(pdf_bytes, source, key=f"{card_key}_{source_idx}")
        st.markdown(
            f'<blockquote class="app-inline-quote">{preview}</blockquote>',
            unsafe_allow_html=True,
        )
    extra = sources[len(visible) :]
    if extra and not expanded:
        with st.expander("More pages", expanded=False):
            for source_idx, source in enumerate(extra, start=len(visible)):
                preview = html.escape(source.get("preview") or "")
                _render_page_preview(pdf_bytes, source, key=f"{card_key}_{source_idx}")
                st.markdown(
                    f'<blockquote class="app-inline-quote">{preview}</blockquote>',
                    unsafe_allow_html=True,
                )


def _render_page_preview(pdf_bytes: bytes | None, source: dict, *, key: str) -> None:
    """Open the page from the source chip, with the passage highlighted and in view."""
    preview_id = f"{key}:{source.get('page')}:{source.get('preview', '')[:40]}"
    if st.button(
        source_chip_label(source),
        key=f"preview_{key}",
        help="Open this page with the passage highlighted.",
        on_click=_toggle_page_preview,
        args=(preview_id,),
    ):
        st.rerun()
    if st.session_state.get(OPEN_PAGE_PREVIEW) != preview_id:
        return
    quote = source.get("preview") or ""
    png = render_highlighted_page(
        pdf_bytes or b"",
        source.get("page"),
        quote,
    )
    if png:
        st.image(png, use_container_width=True)
        ratio = highlight_top_ratio(pdf_bytes or b"", source.get("page"), quote)
        if ratio is not None:
            st.markdown(
                f'<div class="app-page-anchor" data-highlight-top="{ratio:.4f}" hidden></div>',
                unsafe_allow_html=True,
            )
    else:
        st.caption("Could not open that page from the current PDF.")


def source_chip_label(source: dict) -> str:
    """Visitor chip: page, and the section when the excerpt has one."""
    page = source.get("page", "N/A")
    section = str(source.get("section") or "").strip()
    if not section.isdigit():
        found = _SECTION_IN_PREVIEW_RE.search(source.get("preview") or "")
        section = found.group(1) if found else ""
    if section.isdigit():
        return f"Page {page} · Section {section}"
    title = str(source.get("section_title") or "").strip()
    if title and title.lower() not in _SKIP_SECTION_TITLES and "." not in title:
        return f"Page {page} · {title}"
    return f"Page {page}"


def _toggle_page_preview(preview_id: str) -> None:
    """Open or close this page. on_click runs before any ask rerun can skip the button."""
    current = st.session_state.get(OPEN_PAGE_PREVIEW)
    st.session_state[OPEN_PAGE_PREVIEW] = None if current == preview_id else preview_id


def _render_sources_panel(
    sources: list[dict],
    *,
    developer_mode: bool,
    title: str = "Sources",
    expanded: bool = False,
) -> None:
    """Show the page and excerpt so the visitor can check the answer."""
    if not sources:
        return
    with st.expander(title, expanded=expanded):
        st.caption("Page and short excerpt from the document. Check it against the answer.")
        blocks: list[str] = []
        for source in sources:
            page = source.get("page", "N/A")
            preview = html.escape(source.get("preview") or "")
            meta = ""
            if developer_mode and source.get("score") != "N/A":
                meta = (
                    f' <span class="app-source-meta">· relevance '
                    f"{html.escape(str(source['score']))}</span>"
                )
            blocks.append(
                '<div class="app-source-item">'
                f'<div class="app-source-page">Page {html.escape(str(page))}{meta}</div>'
                f'<blockquote class="app-source-quote">{preview}</blockquote>'
                "</div>"
            )
        st.markdown("".join(blocks), unsafe_allow_html=True)
