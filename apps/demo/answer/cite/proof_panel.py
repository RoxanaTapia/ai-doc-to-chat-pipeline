"""Phase D, cite: the highlighted page beside the answer, or under it on a phone."""

from __future__ import annotations

import streamlit as st

from document.preview import painted_page


def render_proof_panel(
    pdf_bytes: bytes | None,
    source: dict[str, object],
    *,
    answer: str = "",
) -> None:
    """The cited page, with the passage marked.

    Story: the PAGE badge is the proof, sitting next to the claim.
    Steps: paint the page, then a hidden anchor so the marker can scroll into view.
    Downstream: the answer card puts this in the side column on a wide screen.
    """
    # Step 1: the page image, or a short miss.
    st.markdown('<div class="app-proof" hidden></div>', unsafe_allow_html=True)
    quote = str(source.get("preview") or "")
    painted = painted_page(pdf_bytes or b"", source.get("page"), quote, answer=answer)
    if painted is None:
        st.caption("Could not open that page from the current PDF.")
        return
    st.image(painted.png, use_container_width=True)
    # Step 2: where the highlight starts, for the scroll script.
    ratio = painted.top_ratio
    if ratio is None:
        return
    st.markdown(
        f'<div class="app-page-anchor" data-highlight-top="{ratio:.4f}" hidden></div>',
        unsafe_allow_html=True,
    )
