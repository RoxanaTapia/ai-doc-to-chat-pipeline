"""Streamlit demo entry: run phases A to D in order. The work lives in the phase folders."""

from __future__ import annotations

import os

# Before tokenizers/sentence-transformers import: avoid a first-ask deadlock.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from pathlib import Path

import streamlit as st
import yaml
from dotenv import load_dotenv

from answer import answer_question
from answer.cite import paint_idle_answers, render_generation_error_banner, seed_capture_storyboard
from document.page import prepare_document, render_document
from document.viewer import render_pdf_viewer
from question.form import render_ask_form
from setup.settings import APP_ROOT, CONFIG_PATH, load_demo_settings
from setup.sidebar import render_client_footer, run_setup
from shared.models import PageSlots
from shared.page_chrome import render_client_hero, render_side_card

_FAVICON = Path(__file__).resolve().parents[2] / "vendor" / "demo-kit" / "favicon-32.png"
st.set_page_config(
    page_title="Ask your document",
    page_icon=str(_FAVICON),
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items={"Get Help": None, "Report a bug": None, "About": None},
)
load_dotenv(dotenv_path=APP_ROOT / ".env")

try:
    SETTINGS = load_demo_settings()
except (FileNotFoundError, OSError, yaml.YAMLError, KeyError, TypeError, ValueError) as exc:
    st.error(f"Configuration error in {CONFIG_PATH}: {exc}")
    st.stop()

# Phase A: setup
show_sidebar = run_setup(settings=SETTINGS)

# The story sits above the two panes. The viewer is left, the chat is right.
render_client_hero(hide_sidebar=not show_sidebar)
prepare_document(settings=SETTINGS)
viewer_col, chat_col = st.columns([1.05, 0.95], gap="large")

# Phase B: ingest, chunk, index, and the scrolling PDF
with viewer_col:
    render_pdf_viewer()
with chat_col:
    doc = render_document(settings=SETTINGS, show_sidebar=show_sidebar)

    # Phase C: question
    seed_capture_storyboard()
    ask = render_ask_form(
        chat_ready=doc.chat_ready,
        uploaded_file=doc.uploaded_file,
        resolved_upload=doc.resolved_upload,
    )

    # Phase D: retrieve, generate, cite
    slots = PageSlots(status=doc.status_slot, chips=ask.chip_slot, answers=ask.answers_slot)
    answer_question(
        query=ask.query,
        chat_ready=doc.chat_ready,
        uploaded_file=doc.uploaded_file,
        settings=SETTINGS,
        slots=slots,
    )
    paint_idle_answers(answers_slot=slots.answers, status_slot=slots.status, query=ask.query)

render_side_card()
render_client_footer(show_sidebar=show_sidebar)
render_generation_error_banner()
