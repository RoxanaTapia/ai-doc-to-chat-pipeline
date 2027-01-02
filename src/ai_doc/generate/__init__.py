"""Write a checked, cited answer.

Front door for the generate stage. Callers import from ``ai_doc.generate``.
The ``write_answer`` submodule stays the implementation. Usage caps and the
demo store guard stay outside this package.
"""

from __future__ import annotations

from collections.abc import Iterator

from . import write_answer as _write_answer


def generate(
    context: str,
    query: str,
    dummy_mode: bool = True,
) -> Iterator[str]:
    """Stream the answer from retrieved context.

    Story: the demo asks for tokens, and this front door hands them through.
    Steps: call the writer.
    """
    # Step 1: stream from the writer.
    return _write_answer.generate(context, query, dummy_mode)


__all__ = [
    "generate",
]
