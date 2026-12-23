"""Developer panel titles and sidebar model names do not crash."""

from __future__ import annotations

from paths import repo_root

from answer.cite.answer_text import dev_panel_title
from setup.sidebar import _human_model_label

DEMO_DIR = repo_root() / "apps" / "demo"


def test_dev_panel_title_shortens_a_real_question() -> None:
    """A question used to shadow the preview helper and raise TypeError."""
    title = dev_panel_title(
        "Source checklist (eval)",
        preview="How long does this confidentiality agreement last for the parties?",
        fallback="turn 1",
    )
    assert title.startswith("Source checklist (eval): ")
    assert title.endswith("…")
    assert "turn 1" not in title


def test_dev_panel_title_uses_the_fallback_when_blank() -> None:
    assert dev_panel_title("Exact context fed to LLM", preview="  ", fallback="live") == (
        "Exact context fed to LLM: live"
    )


def test_openai_and_grok_model_labels() -> None:
    """OpenAI and Grok used to read a name bound only in the Anthropic branch."""
    assert _human_model_label(provider="openai", model="gpt-4.1-mini-2025-04-14") == "GPT-4.1 mini"
    assert _human_model_label(provider="openai", model="gpt-4.1") == "gpt-4.1"
    assert _human_model_label(provider="xai", model="grok-4.7") == "Grok 4.7"
    assert _human_model_label(provider="xai", model="grok-3") == "Grok"
    assert _human_model_label(provider="anthropic", model="claude-haiku-4-5") == "Claude Haiku 4.5"


def test_developer_exit_returns_to_the_site_root() -> None:
    """The retired invite exit path is gone. Exit demo now opens the site root."""
    sidebar = (DEMO_DIR / "setup" / "sidebar.py").read_text(encoding="utf-8")
    assert 'st.sidebar.link_button("Exit demo", "/")' in sidebar
    assert "/invite/exit" not in sidebar
