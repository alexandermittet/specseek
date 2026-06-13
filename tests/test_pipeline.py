"""Tests for the three-stage search pipeline (requires real ML models and inventory)."""

import pytest
import pandas as pd
import numpy as np
from src import config
from src.data import load_inventory
from src.index import EmbeddingIndex
from src.rerank import CrossEncoderReranker
from src.pipeline import search


@pytest.fixture(scope="module")
def search_setup():
    """Load inventory and initialize ML models once per test module."""
    df = load_inventory(config.SAMPLE_INVENTORY_PATH)
    embedding_index = EmbeddingIndex()
    reranker = CrossEncoderReranker()
    embeddings = embedding_index.build_or_load(df, config.SAMPLE_INVENTORY_PATH, config.CACHE_DIR)
    return df, embeddings, embedding_index, reranker


def test_search_with_semantic_query_and_numeric_filter(search_setup):
    """Test searching for 'high memory server for virtualization' with ram_gb_min filter."""
    df, embeddings, embedding_index, reranker = search_setup

    query = "high memory server for virtualization"
    filters = {"ram_gb_min": 256.0}
    top_n = 50
    top_k = 5

    result = search(df, embeddings, embedding_index, reranker, query, filters, top_n, top_k)

    # Check result size
    assert len(result) <= top_k, f"Expected <= {top_k} rows, got {len(result)}"

    # Check hard filter is respected
    assert (result["ram_gb"] >= 256.0).all(), "Some rows violate ram_gb_min filter"

    # Check stage2_score is sorted descending
    if len(result) > 0 and not result["stage2_score"].isna().all():
        scores = result["stage2_score"].values
        assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1)), \
            "stage2_score is not sorted descending"

    # Check rank column
    if len(result) > 0:
        assert (result["rank"] == range(1, len(result) + 1)).all(), \
            "rank column is not 1, 2, 3, ... as expected"


def test_search_empty_query_returns_top_k_with_nan_scores(search_setup):
    """Test searching with empty query returns top_k rows with NaN scores."""
    df, embeddings, embedding_index, reranker = search_setup

    query = ""
    filters = {}
    top_k = 5

    result = search(df, embeddings, embedding_index, reranker, query, filters, top_k=top_k)

    # Should return exactly top_k rows
    assert len(result) == top_k, f"Expected {top_k} rows, got {len(result)}"

    # stage1_score and stage2_score should all be NaN
    assert result["stage1_score"].isna().all(), "stage1_score should be NaN with empty query"
    assert result["stage2_score"].isna().all(), "stage2_score should be NaN with empty query"

    # rank should be 1, 2, 3, ...
    assert (result["rank"] == range(1, len(result) + 1)).all(), \
        "rank column is not 1, 2, 3, ... as expected"


def test_search_filter_matches_zero_rows(search_setup):
    """Test that zero-match filter returns empty DataFrame with correct columns."""
    df, embeddings, embedding_index, reranker = search_setup

    query = "server"
    filters = {"category": ["Server"], "ram_gb_min": 999999.0}

    result = search(df, embeddings, embedding_index, reranker, query, filters)

    # Should be empty
    assert len(result) == 0, "Expected empty result for impossible filter combination"

    # But should have the required columns
    assert "stage1_score" in result.columns, "Missing stage1_score column"
    assert "stage2_score" in result.columns, "Missing stage2_score column"
    assert "rank" in result.columns, "Missing rank column"


def test_search_categorical_filter(search_setup):
    """Test searching with only categorical filter (no semantic query)."""
    df, embeddings, embedding_index, reranker = search_setup

    query = ""
    filters = {"category": ["Server"]}
    top_k = 10

    result = search(df, embeddings, embedding_index, reranker, query, filters, top_k=top_k)

    # All rows should be servers
    assert (result["category"] == "Server").all(), "Filter not applied correctly"

    # Should have rank and NaN scores
    assert "rank" in result.columns
    assert result["stage1_score"].isna().all()
    assert result["stage2_score"].isna().all()

    if len(result) > 0:
        assert (result["rank"] == range(1, len(result) + 1)).all()


def test_search_price_filter_numeric_range(search_setup):
    """Test searching with both min and max price filters."""
    df, embeddings, embedding_index, reranker = search_setup

    query = "storage"
    filters = {"price_usd_min": 500.0, "price_usd_max": 5000.0}
    top_k = 10

    result = search(df, embeddings, embedding_index, reranker, query, filters, top_k=top_k)

    # All rows should respect price range
    assert (result["price_usd"] >= 500.0).all(), "Some rows below price_usd_min"
    assert (result["price_usd"] <= 5000.0).all(), "Some rows above price_usd_max"

    # Results should have valid scores (not NaN, since we have a non-empty query)
    if len(result) > 0:
        assert not result["stage2_score"].isna().any(), "stage2_score should not be NaN with non-empty query"


def test_search_respects_top_n_and_top_k(search_setup):
    """Test that search respects top_n (Stage 1) and top_k (Stage 2) parameters."""
    df, embeddings, embedding_index, reranker = search_setup

    query = "server rack"
    filters = {}

    # Test with different top_k values
    for top_k in [3, 5, 10]:
        result = search(df, embeddings, embedding_index, reranker, query, filters, top_k=top_k)
        assert len(result) <= top_k, f"Result exceeds top_k={top_k}"


def test_search_preserves_inventory_columns(search_setup):
    """Test that search result includes all original inventory columns."""
    df, embeddings, embedding_index, reranker = search_setup

    query = "cpu"
    filters = {}

    result = search(df, embeddings, embedding_index, reranker, query, filters, top_k=5)

    # Check that original columns are present
    original_columns = ["item_id", "name", "category", "vendor", "ram_gb", "price_usd"]
    for col in original_columns:
        assert col in result.columns, f"Missing original column: {col}"

    # Check that new scoring columns are present
    assert "stage1_score" in result.columns
    assert "stage2_score" in result.columns
    assert "rank" in result.columns


def test_search_multiple_categorical_filters(search_setup):
    """Test combining multiple categorical filters."""
    df, embeddings, embedding_index, reranker = search_setup

    query = ""
    filters = {"category": ["Server", "GPU"], "vendor": ["Dell", "NVIDIA"]}
    top_k = 20

    result = search(df, embeddings, embedding_index, reranker, query, filters, top_k=top_k)

    # All rows should match both filters
    assert (result["category"].isin(["Server", "GPU"])).all()
    assert (result["vendor"].isin(["Dell", "NVIDIA"])).all()


def test_search_no_query_no_filters(search_setup):
    """Test searching with no query and no filters returns top_k rows."""
    df, embeddings, embedding_index, reranker = search_setup

    query = ""
    filters = {}
    top_k = 7

    result = search(df, embeddings, embedding_index, reranker, query, filters, top_k=top_k)

    assert len(result) == top_k, f"Expected {top_k} rows, got {len(result)}"
    assert result["stage1_score"].isna().all()
    assert result["stage2_score"].isna().all()
    assert (result["rank"] == range(1, len(result) + 1)).all()


def test_search_handles_nan_in_numeric_columns(search_setup):
    """Test that numeric filters correctly exclude NaN values."""
    df, embeddings, embedding_index, reranker = search_setup

    query = ""
    # Filter by ram_gb to ensure only rows with valid ram_gb values are returned
    filters = {"ram_gb_min": 1.0}
    top_k = 50

    result = search(df, embeddings, embedding_index, reranker, query, filters, top_k=top_k)

    # All returned rows must have non-NaN ram_gb >= 1
    assert pd.notna(result["ram_gb"]).all(), "Filter allowed NaN values in ram_gb"
    assert (result["ram_gb"] >= 1.0).all()
