"""Tests for explain_match() from src.explain."""

import pandas as pd

from src.explain import explain_match


def test_empty_query_returns_empty_string():
    """Empty query string should return ''."""
    row = pd.Series({"search_text": "Dell R640 16GB RAM"})
    assert explain_match("", row) == ""
    assert explain_match("   ", row) == ""


def test_matched_keywords_in_search_text():
    """Query with words in search_text should return 'Matched keywords:' with those words."""
    row = pd.Series({"search_text": "Dell R640 16GB RAM SSD"})
    result = explain_match("R640 RAM", row)
    assert result.startswith("Matched keywords:")
    assert "r640" in result.lower()
    assert "ram" in result.lower()


def test_no_token_overlap_returns_semantic_match():
    """Query with no token overlap should return 'Matched by semantic similarity'."""
    row = pd.Series({"search_text": "Dell R640 16GB RAM"})
    result = explain_match("high-performance computer", row)
    assert result == "Matched by semantic similarity"


def test_partial_match_keywords():
    """Partial keyword match should include matched keywords in the explanation."""
    row = pd.Series({"search_text": "vendor xyz model 12345 price 500"})
    result = explain_match("model 12345", row)
    assert result.startswith("Matched keywords:")
    assert "model" in result.lower()
    assert "12345" in result


def test_case_insensitive_matching():
    """Keyword matching should be case-insensitive."""
    row = pd.Series({"search_text": "Dell R640 Server"})
    result = explain_match("DELL R640", row)
    assert result.startswith("Matched keywords:")
    assert "dell" in result.lower()
    assert "r640" in result.lower()
