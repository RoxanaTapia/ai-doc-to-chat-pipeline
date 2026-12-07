"""Phase D, answer: developer-only panels for metrics, context, chunks, and the eval checklist."""

from __future__ import annotations

from typing import Any

import streamlit as st

from answer.cite import dev_panel_title, question_preview
from setup.session_keys import (
    DEVELOPER_MODE,
    ENABLE_RERANKER,
    LAST_RETRIEVAL_METRICS,
    LAST_RETRIEVAL_MODE,
    RETRIEVAL_STRATEGY,
)
from setup.settings import DemoSettings
from shared.models import LookUp, Retrieved


def show_developer_panels(
    look_up: LookUp,
    *,
    question: str,
    total_ms: float,
    settings: DemoSettings,
) -> None:
    """Remember the metrics; developers also get the warning and three expanders."""
    retrieved = look_up.retrieved
    if retrieved.warning and st.session_state[DEVELOPER_MODE]:
        st.caption(retrieved.warning)
    st.session_state[LAST_RETRIEVAL_METRICS] = _retrieval_metrics(look_up, total_ms=total_ms)
    if not st.session_state[DEVELOPER_MODE]:
        return
    query_preview = question_preview(question)
    if st.session_state[LAST_RETRIEVAL_METRICS]:
        _render_metrics_panel(query_preview, warning=retrieved.warning)
    _render_context_panel(query_preview, retrieved=retrieved, top_k=settings.retrieval_config.top_k)
    _render_raw_chunks_panel(query_preview, retrieved=retrieved)


def _retrieval_metrics(look_up: LookUp, *, total_ms: float) -> dict[str, Any]:
    retrieved = look_up.retrieved
    return {
        "strategy": st.session_state[RETRIEVAL_STRATEGY],
        "mode": st.session_state[LAST_RETRIEVAL_MODE],
        "reranker_enabled": st.session_state[ENABLE_RERANKER],
        "retrieved_chunks": len(retrieved.raw_results),
        "context_chars": len(retrieved.context),
        "retrieval_ms": round(retrieved.retrieval_ms, 1),
        "rerank_ms": round(retrieved.rerank_ms, 1),
        "generation_ms": round(look_up.generated.generation_ms, 1),
        "total_ms": round(total_ms, 1),
        **retrieved.diag,
    }


def _render_metrics_panel(query_preview: str, *, warning: str | None) -> None:
    with st.expander(
        dev_panel_title("Retrieval metrics (last run)", preview=query_preview, fallback="live"),
        expanded=False,
    ):
        metrics = st.session_state[LAST_RETRIEVAL_METRICS]
        st.markdown(
            f"- strategy: `{metrics['strategy']}`  \n"
            f"- mode: `{metrics['mode']}`  \n"
            f"- reranker enabled: `{metrics['reranker_enabled']}`  \n"
            f"- candidates (dense/sparse/fused): "
            f"`{metrics.get('dense_candidates', 0)}` / "
            f"`{metrics.get('sparse_candidates', 0)}` / "
            "`"
            f"{metrics.get('fused_candidates', metrics.get('dense_candidates', 0))}"
            "`"
            "  \n"
            f"- selected before rerank: "
            f"`{metrics.get('selected_before_rerank', 0)}`  \n"
            f"- retrieved chunks: `{metrics['retrieved_chunks']}`  \n"
            f"- context chars: `{metrics['context_chars']}`  \n"
            f"- timing ms (retrieval/rerank/generation/total): "
            f"`{metrics['retrieval_ms']}` / `{metrics['rerank_ms']}` / "
            f"`{metrics['generation_ms']}` / `{metrics['total_ms']}`"
        )
        if warning:
            st.caption(f"Retrieval warning: {warning}")


def _render_context_panel(query_preview: str, *, retrieved: Retrieved, top_k: int) -> None:
    with st.expander(
        dev_panel_title("Exact context fed to LLM", preview=query_preview, fallback="live"),
        expanded=False,
    ):
        st.code(retrieved.context, language="text")
        chunk_count = len(retrieved.raw_results)
        st.caption(f"• {chunk_count} chunks • {len(retrieved.context)} chars · top-k={top_k}")


def _render_raw_chunks_panel(query_preview: str, *, retrieved: Retrieved) -> None:
    with st.expander(
        dev_panel_title("Retrieved raw chunks + scores", preview=query_preview, fallback="live"),
        expanded=False,
    ):
        for i, (doc, _raw_score) in enumerate(retrieved.raw_results, start=1):
            similarity = doc.metadata.get("similarity")
            score = round(similarity, 3) if isinstance(similarity, (float, int)) else "N/A"
            st.markdown(
                f"**Chunk {i}** (similarity score: {score})  \n"
                f"Page: {doc.metadata.get('page', '?')}"
            )
            st.code(doc.page_content, language="text")


def render_source_checklist(
    sources: list[dict],
    *,
    target_section: str | None = None,
    title: str = "Source checklist (eval)",
) -> None:
    """Show page, excerpt, and on-section so a developer can score the answer."""
    if not sources:
        return
    with st.expander(title, expanded=False):
        if target_section:
            st.caption(
                f"Target section: **{target_section}**. The auto-tag is a heuristic. "
                "Confirm it when you score."
            )
        else:
            st.caption("No section in the question. The on-section column shows N/A.")
        for source_idx, source in enumerate(sources, start=1):
            preview = source.get("checklist_preview") or source.get("preview", "")
            st.markdown(
                f"{source_idx}. **Page {source['page']}** · "
                f"on-section {_on_section_label(source.get('on_section'))}  \n"
                f"> {preview}"
            )
        if target_section:
            on_count = sum(1 for source in sources if source.get("on_section") is True)
            st.caption(
                f"Auto on-section count: **{on_count}/{len(sources)}** "
                "(Round 4 bar: ≥3/5 on-section for Q1 and Q2)."
            )


def _on_section_label(on_section: bool | None) -> str:
    """Turn the on-section flag into the checklist word."""
    if on_section is True:
        return "Yes"
    if on_section is False:
        return "No"
    return "N/A"


def render_eval_context_panel(
    eval_context: str,
    *,
    target_section: str | None = None,
    chunk_count: int | None = None,
    title: str = "Exact context fed to LLM",
    top_k: int,
) -> None:
    """Keep the exact context visible so a developer can see what the model was given."""
    with st.expander(title, expanded=False):
        st.code(eval_context, language="text")
        chunk_note = f" • {chunk_count} chunks" if chunk_count else ""
        st.caption(f"• {len(eval_context)} chars{chunk_note} · top-k={top_k}")
        if target_section == "3":
            st.info(
                "Round 4 Q2 diagnostic: if return/destroy or termination language "
                "appears **in this context**, retrieval is likely at fault; "
                "if Section 3 duties are here but missing from the answer, "
                "generation is likely at fault."
            )
