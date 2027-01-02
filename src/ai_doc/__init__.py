"""Retrieval core: grounded answers from a PDF, with page citations.

The Streamlit demo stays outside this package. Importing ``ai_doc`` does not
import Streamlit.
"""

from ai_doc.generate.providers import resolve_llm_provider_name

__version__ = "2.0.0"

__all__ = [
    "resolve_llm_provider_name",
]
