"""Retrieval core: grounded answers from a PDF, with page citations.

The Streamlit demo stays outside this package. Importing ``ai_doc`` does not
import Streamlit.
"""

from ai_doc.answer.generate import generate_answer, generate_answer_stream
from ai_doc.answer.providers import resolve_llm_provider_name

__version__ = "1.0.0"

__all__ = [
    "generate_answer",
    "generate_answer_stream",
    "resolve_llm_provider_name",
]
