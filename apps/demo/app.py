"""Streamlit demo entry. The work lives in the tour files.

Story: a visitor opens the page, the sample is ready, and the tour walks them through.
Steps: page config, settings, setup, the document, the tour, then the footer.
"""

from __future__ import annotations

import os

# Before tokenizers/sentence-transformers import: avoid a first-ask deadlock.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from pathlib import Path

import streamlit as st
import yaml
from dotenv import load_dotenv

from pdf.open_pdf import prepare_document
from setup.settings import APP_ROOT, CONFIG_PATH, DemoSettings, load_demo_settings
from setup.start import start_session
from tour.flow import render_guided_demo
from tour.page.footer import render_client_footer

_FAVICON = Path(__file__).resolve().parent / "static" / "brand" / "favicon.png"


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
    start_session(retrieve=settings.retrieve)
    # Step 2: document
    prepare_document(index=settings.index)
    # Step 3: tour. Story, question, not in the document, your turn, then the close.
    render_guided_demo(settings=settings)
    # Step 4: footer
    render_client_footer()


configure_page()
# Streamlit runs the script top to bottom on every rerun, so no if __name__ guard is needed.
main()
