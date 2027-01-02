"""Write a checked, cited answer.

Front door for the generate stage. Callers import from ``ai_doc.answer``.
The ``generate`` submodule stays the implementation. Usage caps and the
demo store guard stay outside this package.
"""

from __future__ import annotations

from collections.abc import Iterator

from . import generate as _generate


def generate_answer(context: str, query: str, dummy_mode: bool = True) -> str:
    """Write the answer from retrieved context."""
    return _generate.generate_answer(context, query, dummy_mode)


def generate_answer_stream(
    context: str,
    query: str,
    dummy_mode: bool = True,
) -> Iterator[str]:
    """Stream the answer from retrieved context."""
    return _generate.generate_answer_stream(context, query, dummy_mode)


__all__ = [
    "generate_answer",
    "generate_answer_stream",
]
