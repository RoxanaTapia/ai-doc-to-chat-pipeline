"""Load the RAG prompt template from configs/prompts.yaml.

Story: the hosted model reads one template with context and the question.
Steps: prefer a single template, else join system and user templates, else the default.
Downstream: prompt_for_generation fills this template.
"""

from __future__ import annotations

from functools import lru_cache

import yaml

from ai_doc.rag.yaml_config import PROMPTS_PATH

DEFAULT_PROMPT_TEMPLATE = (
    "You are a precise and concise legal assistant.\n"
    "Answer ONLY using information from the provided context.\n"
    "If the context does not contain the answer, reply with exactly this "
    "sentence and nothing else: "
    "\"This isn't in the document, so I won't guess. Ask about something it covers.\"\n"
    "Do not give partial or adjacent answers. If a penalty, fee, or amount is "
    "not in the context, do not infer from nearby remedies or injunctive relief.\n\n"
    "Extracted context:\n"
    "{context}\n\n"
    "User question:\n"
    "{question}\n\n"
    "Answer (keep it short, clear, and cite the source when possible):"
)


@lru_cache(maxsize=1)
def load_rag_prompt() -> str:
    """Load and cache the raw RAG prompt template from YAML config."""
    if not PROMPTS_PATH.exists():
        return DEFAULT_PROMPT_TEMPLATE
    with PROMPTS_PATH.open(encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    prompt_cfg = config.get("rag_prompt", {}) or {}
    direct_template = prompt_cfg.get("template")
    if direct_template:
        return direct_template
    system_template = (prompt_cfg.get("system_template") or "").strip()
    user_template = (prompt_cfg.get("user_template") or "").strip()
    if system_template and user_template:
        return f"{system_template}\n\n{user_template}"
    return DEFAULT_PROMPT_TEMPLATE
