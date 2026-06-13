"""Generate short, human-readable explanations for why a result matched a search query."""

import re

import pandas as pd


def _tokenize(text: str) -> list[str]:
    """Lowercase word tokenizer (mirrors the tokenizer used for BM25 in src/index.py)."""
    return re.findall(r"\w+", text.lower())


def explain_match(query: str, row: pd.Series) -> str:
    """Explain why `row` matched `query`.

    Compares query tokens against the item's search_text tokens to surface
    exact keyword matches (model numbers, vendor names, spec values) that the
    BM25 signal picked up, as distinct from a purely semantic (embedding) match.
    Returns "" if the query is empty.
    """
    if not query or not query.strip():
        return ""

    query_tokens = set(_tokenize(query))
    text_tokens = set(_tokenize(str(row.get("search_text", ""))))
    matched = sorted(query_tokens & text_tokens)

    if matched:
        return f"Matched keywords: {', '.join(matched)}"
    return "Matched by semantic similarity"
