"""Build the RAG prompt from the YAML template or the default.

Story: the model reads one string with the retrieved context and the question.
Steps: load the template, fill context and question, fall back if the template is invalid.
Downstream: every hosted provider calls prompt_for_generation.
"""

from __future__ import annotations

import logging

from ai_doc.prompt_template import DEFAULT_PROMPT_TEMPLATE, load_rag_prompt
from ai_doc.yaml_config import PROMPTS_PATH

logger = logging.getLogger(__name__)


def format_prompt(template: str, context: str, query: str) -> str:
    """Render prompt template while supporting `question` and legacy `query` keys."""
    try:
        # Provide both keys so mixed templates using {question} and {query} work.
        return template.format(context=context, question=query, query=query)
    except (KeyError, ValueError) as exc:
        logger.warning("Invalid prompt template; falling back to default template: %s", exc)
        return DEFAULT_PROMPT_TEMPLATE.format(context=context, question=query, query=query)


def prompt_for_generation(context: str, query: str) -> str:
    """Build the RAG prompt from YAML template (or default)."""
    prompt_template = load_rag_prompt() if PROMPTS_PATH.exists() else DEFAULT_PROMPT_TEMPLATE
    return format_prompt(prompt_template, context=context, query=query)
