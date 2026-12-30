"""AppTest helpers for a Streamlit session."""

from __future__ import annotations

import pytest
from paths import repo_root

from tour.copy.sentences import STARTER_CHIPS, YOUR_TURN_CHIPS

PROJECT_ROOT = repo_root()
DEMO_DIR = PROJECT_ROOT / "apps" / "demo"

TERM_QUESTION = STARTER_CHIPS[0]["question"]
LAW_QUESTION = STARTER_CHIPS[1]["question"]
FEE_QUESTION = STARTER_CHIPS[2]["question"]
ASK_KEY = "ask_submit"
SEND_KEY = "FormSubmitter:chat_form_your_box-Send"
SCRIPTED_SEND_KEY = "FormSubmitter:chat_form_ask_box_script-Send"
TERM_CHIP_KEY = f"chip_{YOUR_TURN_CHIPS[0]['label']}"
SUGGESTION_LABEL = YOUR_TURN_CHIPS[0]["label"]


def session_get(at, key, default=None):
    try:
        return at.session_state[key]
    except Exception:
        return default


def _plain(text: str) -> str:
    return text.replace("&#x27;", "'").replace("&amp;", "&")


def card_questions(at) -> list[str]:
    """Questions on open cards, plus the one-line row of a collapsed turn."""
    found: list[str] = []
    for block in at.markdown:
        value = block.value or ""
        if 'class="app-you-ask__q"' in value:
            text = value.split('class="app-you-ask__q">', 1)[1].split("</p>", 1)[0]
            found.append(_plain(text))
            continue
        if 'class="app-answer-q' not in value:
            continue
        text = value.split(">", 1)[-1].rsplit("<", 1)[0]
        found.append(_plain(text))
    for expander in getattr(at, "expander", []) or []:
        label = str(getattr(expander, "label", "") or "").replace("&#x27;", "'")
        question = label.split(" · ", 1)[0].strip()
        if question:
            found.append(question)
    return found


def has_button(at, key: str) -> bool:
    try:
        return at.button(key) is not None
    except KeyError:
        return False


def open_questions(at) -> None:
    """Open Your turn, where the box and the three questions live."""
    at.session_state["demo_step"] = 4
    at.session_state["demo_furthest"] = 4
    at.run(timeout=30)


def _text_input(at, key: str):
    for box in at.text_input:
        if getattr(box, "key", None) == key:
            return box
    raise KeyError(key)


def ask(at, question: str) -> None:
    """Type on Your turn and send once. The tour has no chip buttons."""
    if session_get(at, "demo_step") != 4:
        open_questions(at)
    _text_input(at, "your_box").set_value(question)
    at.button(SEND_KEY).click()
    at.run(timeout=30)


def suggestions_visible(at) -> bool:
    blob = markdown_blob(at)
    return "Suggested questions" in blob and SUGGESTION_LABEL in blob


def chip_button_keys(at) -> set[str]:
    keys: set[str] = set()
    for btn in at.button:
        key = getattr(btn, "key", None)
        if key and str(key).startswith("chip_"):
            keys.add(str(key))
    return keys


def markdown_blob(at) -> str:
    return "\n".join(block.value or "" for block in at.markdown)


def anchor_open(markup: str, label: str) -> str:
    """The opening tag of the link whose visible text is ``label``."""
    start = markup.find(f">{label}</a>")
    assert start != -1, label
    open_at = markup.rfind("<a", 0, start)
    assert open_at != -1, label
    return markup[open_at:start]


def header_parts_present(at) -> dict[str, bool]:
    """The header row must keep its three cells through load, ask, and answer."""
    blob = markdown_blob(at)
    own_keys = {str(getattr(btn, "key", "") or "") for btn in at.button}
    return {
        "toolbar": "app-toolbar-mark" in blob,
        "privacy": "privacy_open" in own_keys,
        "doc_card": "app-doc-flat" in blob,
        "status": "app-status" in blob,
        "ask": ASK_KEY in own_keys,
        "no_own_pdf": "own_pdf_toggle" not in own_keys,
    }


def assert_header_intact(at) -> None:
    parts = header_parts_present(at)
    missing = [name for name, present in parts.items() if not present]
    assert not missing, f"header missing {missing} in {parts}"


def plain_markdown_values(at) -> list[str]:
    values: list[str] = []
    for block in at.markdown:
        value = (block.value or "").strip()
        if value and "<" not in value:
            values.append(value)
    return values


def chip_label_visible(at) -> bool:
    """True when the starter-chip label or a chip button is on the page."""
    if chip_button_keys(at):
        return True
    for block in at.markdown:
        value = block.value or ""
        # Theme CSS also mentions .app-chip-mark; ignore <style> blocks.
        if "<style" in value:
            continue
        if 'class="app-chips-label app-chip-mark"' in value:
            return True
    return False


def page_badge_visible(at) -> bool:
    if any('class="app-page-badge"' in (block.value or "") for block in at.markdown):
        return True
    return any(str(getattr(btn, "label", "") or "").startswith("Page ") for btn in at.button)


def show_page_buttons(at) -> list[str]:
    found: list[str] = []
    for btn in at.button:
        label = getattr(btn, "label", None) or ""
        key = str(getattr(btn, "key", "") or "")
        if label == "Show page" or key.startswith("preview_"):
            found.append(key or label)
    return found


def inline_quote_visible(at) -> bool:
    return any('class="app-inline-quote"' in (block.value or "") for block in at.markdown)


def status_trace(at, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record doc_status transitions around generation and the post-ask rerun."""
    import streamlit as st

    import ai_doc.rag as rag
    import ai_doc.rag.answer.generate as generation

    trace: list[str] = []
    real_stream = generation.generate_answer_stream
    real_rerun = st.rerun

    def _tracked_stream(*args, **kwargs):
        trace.append(f"gen_start:{session_get(at, 'doc_status')}")
        yield from real_stream(*args, **kwargs)
        trace.append(f"gen_end:{session_get(at, 'doc_status')}")

    def _tracked_rerun(*args, **kwargs):
        trace.append(f"rerun:{session_get(at, 'doc_status')}")
        return real_rerun(*args, **kwargs)

    monkeypatch.setattr(generation, "generate_answer_stream", _tracked_stream)
    monkeypatch.setattr(rag, "generate_answer_stream", _tracked_stream)
    monkeypatch.setattr(st, "rerun", _tracked_rerun)
    return trace
