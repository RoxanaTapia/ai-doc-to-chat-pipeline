"""Streamlit demo entry. The work lives in the tour files.

Story: a visitor opens the page, the sample is ready, and the tour walks them through.
Steps: page config, settings, setup, the document, the tour, the footer, then the error banner.
"""

from __future__ import annotations

import os

# Before tokenizers/sentence-transformers import: avoid a first-ask deadlock.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from pathlib import Path

import streamlit as st
import yaml
from dotenv import load_dotenv

from document.page import prepare_document
from setup.settings import APP_ROOT, CONFIG_PATH, DemoSettings, load_demo_settings
from setup.start import start_session
from tour.answer import render_generation_error_banner
from tour.chrome.page_chrome import render_client_footer
from tour.flow import render_guided_demo

_FAVICON = Path(__file__).resolve().parent / "static" / "brand" / "favicon-32.png"


def configure_page() -> None:
    """Title, icon, and layout. This is the first Streamlit call."""
    st.set_page_config(
        page_title="Ask your document",
        page_icon=str(_FAVICON),
        layout="wide",
        initial_sidebar_state="collapsed",
        menu_items={"Get Help": None, "Report a bug": None, "About": None},
    )


def load_settings() -> DemoSettings:
    """Read .env and the demo settings. A bad config stops the page."""
    load_dotenv(dotenv_path=APP_ROOT / ".env")
    try:
        return load_demo_settings()
    except (FileNotFoundError, OSError, yaml.YAMLError, KeyError, TypeError, ValueError) as exc:
        st.error(f"Configuration error in {CONFIG_PATH}: {exc}")
        st.stop()


def main() -> None:
    """One page, in the order the visitor sees it."""
    settings = load_settings()
    # Step 1: setup
    show_sidebar = start_session(settings=settings)
    # Step 2: document
    prepare_document(settings=settings)
    # Step 3: tour. Story, question, not in the document, your turn, then the close.
    render_guided_demo(settings=settings, show_sidebar=show_sidebar)
    # Step 4: footer
    render_client_footer(show_sidebar=show_sidebar)
    # Step 5: error banner
    render_generation_error_banner()


configure_page()
# Streamlit runs the script top to bottom on every rerun, so no if __name__ guard is needed.
main()
