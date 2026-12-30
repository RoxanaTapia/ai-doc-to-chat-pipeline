"""Refusal copy and whether the retrieved context is enough to answer."""

from __future__ import annotations

import re

INSUFFICIENT_CONTEXT_ANSWER = (
    "This isn't in the document, so I won't guess. Ask about something it covers."
)
REFUSAL_CORE_PHRASE = "this isn't in the document"
_CURLY_QUOTES = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u02bc": "'",
    }
)
AMOUNT_QUERY_RE = re.compile(r"(?i)\b(fee|penalty|amount|liquidated damages)\b")
MONEY_AMOUNT_RE = re.compile(
    r"(?i)"
    r"([$€£]\s?\d[\d,]*(?:\.\d+)?)"
    r"|(\d[\d,]*(?:\.\d+)?\s?(?:usd|eur|gbp|dollars?|euros?|pounds?))"
    r"|((?:usd|eur|gbp|dollars?|euros?|pounds?)\s?\d[\d,]*)"
)
_UNSPECIFIED_RE = re.compile(
    r"(?i)(\bnot (specified|stated|mentioned)\b|\bno\b.{0,60}\b(specified|stated|mentioned)\b)"
)


# Light English stopwords for answer↔chunk overlap (keep the set tiny).
OVERLAP_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "with",
    }
)
TOKEN_RE = re.compile(r"[a-z0-9]+")

OBLIGATION_QUERY_RE = re.compile(
    r"(?i)\b("
    r"must not|must agree|agree not|obligat|prohibit|prohibition|"
    r"duties|requirements|shall not|what must .+ not do"
    r")\b"
)
OBLIGATION_CONTEXT_MARKERS_RE = re.compile(
    r"(?i)\b("
    r"agree not to|shall not|refrain from|must not|prohibit|"
    r"shall:|restrict access|without .{0,40} (?:consent|authorization)"
    r")\b"
)


def normalize_refusal_text(text: str) -> str:
    """Lowercase, straighten curly quotes, and collapse whitespace."""
    return " ".join((text or "").translate(_CURLY_QUOTES).lower().split())


def query_expects_amount(query: str) -> bool:
    """True when the question asks for a fee, penalty, or amount."""
    return bool(AMOUNT_QUERY_RE.search(query or ""))


def _has_substantive_content_besides_unspecified(normalized: str) -> bool:
    """True when text still has a fact after the 'not specified' clause is removed."""
    remainder = _UNSPECIFIED_RE.sub(" ", normalized)
    tokens = [tok for tok in TOKEN_RE.findall(remainder) if tok not in OVERLAP_STOPWORDS]
    return any(tok.isdigit() for tok in tokens) or len(tokens) >= 2


def is_insufficient_answer(text: str, query: str | None = None) -> bool:
    """True for the sentinel, or a 'not specified' miss on a fee question or empty reply."""
    normalized = normalize_refusal_text(text)
    if not normalized:
        return False
    if REFUSAL_CORE_PHRASE in normalized:
        return True
    if not _UNSPECIFIED_RE.search(normalized):
        return False
    if query_expects_amount(query or ""):
        return True
    return not _has_substantive_content_besides_unspecified(normalized)


def context_has_money_amount(context: str) -> bool:
    """True when retrieved text names a currency amount (not a bare year or count)."""
    return bool(MONEY_AMOUNT_RE.search(context or ""))


def visitor_refusal_answer(text: str, query: str | None = None) -> str:
    """Show the exact sentinel whenever the raw answer is a miss."""
    if is_insufficient_answer(text, query):
        return INSUFFICIENT_CONTEXT_ANSWER
    return text or ""


def query_expects_obligations(query: str) -> bool:
    return bool(OBLIGATION_QUERY_RE.search(query or ""))


def context_has_obligation_markers(context: str) -> bool:
    return bool(OBLIGATION_CONTEXT_MARKERS_RE.search(context or ""))


def context_sufficient_for_query(query: str, context: str) -> tuple[bool, str | None]:
    """
    Return (True, None) when context is adequate to attempt generation.

    Tuning #3: obligation questions with no obligation language in context → insufficient.
    """
    if not (context or "").strip():
        return False, "empty_context"

    if query_expects_obligations(query) and not context_has_obligation_markers(context):
        return False, "obligation_markers_missing"

    if query_expects_amount(query) and not context_has_money_amount(context):
        return False, "amount_missing"

    return True, None
