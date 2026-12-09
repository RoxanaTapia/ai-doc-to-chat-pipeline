"""Streamlit demo entry. The work lives in the step files."""

from __future__ import annotations

import os

# Before tokenizers/sentence-transformers import: avoid a first-ask deadlock.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from pathlib import Path

import streamlit as st
import yaml
from dotenv import load_dotenv

from answer.cite import render_generation_error_banner
from document.page import prepare_document
from setup.settings import APP_ROOT, CONFIG_PATH, load_demo_settings
from setup.sidebar import render_client_footer, run_setup
from steps.flow import render_guided_demo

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
prepare_document(settings=SETTINGS)

# The tour: story, question, not in the document, your turn, then the close.
render_guided_demo(settings=SETTINGS, show_sidebar=show_sidebar)
render_client_footer(show_sidebar=show_sidebar)
render_generation_error_banner()
