from __future__ import annotations

import os

# Before tokenizers/sentence-transformers import: avoid a first-ask deadlock.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from pathlib import Path

import streamlit as st
import yaml
from dotenv import load_dotenv

from answer_cards import paint_idle_answers, render_generation_error_banner, seed_capture_storyboard
from ask_flow import answer_question
from ask_form import render_ask_form
from document_flow import render_document
from settings import APP_ROOT, CONFIG_PATH, load_demo_settings
from sidebar import render_client_footer, run_setup

_FAVICON = Path(__file__).resolve().parents[2] / "vendor" / "demo-kit" / "favicon-32.png"
st.set_page_config(
    page_title="Ask your document",
    page_icon=str(_FAVICON),
    layout="centered",
    initial_sidebar_state="collapsed",
    menu_items={"Get Help": None, "Report a bug": None, "About": None},
)
load_dotenv(dotenv_path=APP_ROOT / ".env")

try:
    SETTINGS = load_demo_settings()
except (FileNotFoundError, OSError, yaml.YAMLError, KeyError, TypeError, ValueError) as exc:
    st.error(f"Configuration error in {CONFIG_PATH}: {exc}")
    st.stop()

# Phase A: session, presentation mode, and the developer sidebar.
show_sidebar = run_setup(settings=SETTINGS)

# Phase B: the sample or an upload, indexed and ready to search.
doc = render_document(settings=SETTINGS, show_sidebar=show_sidebar)

# Phase C: the question box and starter chips.
seed_capture_storyboard()
ask = render_ask_form(
    chat_ready=doc.chat_ready,
    uploaded_file=doc.uploaded_file,
    resolved_upload=doc.resolved_upload,
)

# Phase D: answer the queued question (that path reruns), then paint cards.
answer_question(
    query=ask.query,
    chat_ready=doc.chat_ready,
    uploaded_file=doc.uploaded_file,
    settings=SETTINGS,
    status_slot=doc.status_slot,
    chip_slot=ask.chip_slot,
    answers_slot=ask.answers_slot,
)
paint_idle_answers(answers_slot=ask.answers_slot, status_slot=doc.status_slot, query=ask.query)
render_client_footer(show_sidebar=show_sidebar)
render_generation_error_banner()
