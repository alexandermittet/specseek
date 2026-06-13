"""Tests for the hard-filter module (no ML models needed)."""

import pandas as pd
from src import config
from src.filters import apply_hard_filters, detect_filter_columns


def build_test_inventory():
    """Build a small test DataFrame with diverse rows and NaN values."""
    return pd.DataFrame({
        "item_id": ["item_1", "item_2", "item_3", "item_4", "item_5", "item_6"],
        "name": ["Server A", "NIC B", "RAM C", "Switch D", "GPU E", "CPU F"],
        "category": ["Server", "NIC", "RAM", "Switch", "GPU", "CPU"],
        "vendor": ["Dell", "Mellanox", "Corsair", "Cisco", "NVIDIA", "Intel"],
        "model_number": ["R640", "CX-5", "DDR4-16GB", "C9200", "A40", "Xeon"],
        "description": ["High-end server", "Network card", "Memory module", "Switch", "GPU card", "Processor"],
        "ram_gb": [256.0, float("nan"), 16.0, float("nan"), 8.0, 24.0],
        "storage_tb": [10.0, float("nan"), float("nan"), 2.0, 1.0, float("nan")],
        "cpu_cores": [32.0, float("nan"), float("nan"), float("nan"), 5120.0, 24.0],
        "form_factor": ["2U", "PCIe", "DIMM", "Rack", "Slot", "LGA4094"],
        "price_usd": [5000.0, 800.0, 150.0, 3000.0, 7000.0, 2500.0],
        "power_watts": [500.0, 50.0, 10.0, 200.0, 250.0, 95.0],
        "in_stock": [True, True, False, True, False, True],
    })


def test_no_filters_returns_full_dataframe():
    """With no filters, the output should match the input exactly."""
    df = build_test_inventory()
    result = apply_hard_filters(df, {})
    assert len(result) == len(df)
    assert result.reset_index(drop=True).equals(df)


def test_numeric_min_filter_excludes_nan_and_below_threshold():
    """A numeric _min filter excludes NaN rows in that column and rows below threshold."""
    df = build_test_inventory()
    # ram_gb_min: 100 should exclude rows with ram_gb < 100 and rows with NaN
    # Rows: item_1 (256), item_2 (NaN), item_3 (16), item_4 (NaN), item_5 (8), item_6 (24)
    # Expected: only item_1 (256)
    result = apply_hard_filters(df, {"ram_gb_min": 100.0})
    assert len(result) == 1
    assert result.iloc[0]["item_id"] == "item_1"
    assert result.iloc[0]["ram_gb"] == 256.0


def test_numeric_max_filter_excludes_above_threshold_and_nan():
    """A numeric _max filter excludes rows above the threshold and rows with NaN."""
    df = build_test_inventory()
    # price_usd_max: 1000 should exclude rows with price_usd > 1000 and NaN (none here)
    # Rows: item_1 (5000), item_2 (800), item_3 (150), item_4 (3000), item_5 (7000), item_6 (2500)
    # Expected: item_2 (800), item_3 (150)
    result = apply_hard_filters(df, {"price_usd_max": 1000.0})
    assert len(result) == 2
    assert set(result["item_id"].tolist()) == {"item_2", "item_3"}


def test_categorical_filter_keeps_matching_values():
    """A categorical filter keeps only rows matching the allowed values."""
    df = build_test_inventory()
    # category: ["Server", "CPU"] should keep only those categories
    # Expected: item_1 (Server), item_6 (CPU)
    result = apply_hard_filters(df, {"category": ["Server", "CPU"]})
    assert len(result) == 2
    assert set(result["item_id"].tolist()) == {"item_1", "item_6"}


def test_combining_numeric_and_categorical_filters():
    """Numeric and categorical filters are combined with AND logic."""
    df = build_test_inventory()
    # category: ["Server", "RAM"] AND price_usd_max: 3000
    # Rows matching category: item_1 (Server, 5000), item_3 (RAM, 150)
    # After price filter: item_3 (RAM, 150)
    result = apply_hard_filters(df, {"category": ["Server", "RAM"], "price_usd_max": 3000.0})
    assert len(result) == 1
    assert result.iloc[0]["item_id"] == "item_3"


def test_empty_categorical_list_means_no_filter():
    """An empty categorical list should not filter (all rows pass)."""
    df = build_test_inventory()
    result = apply_hard_filters(df, {"category": []})
    assert len(result) == len(df)


def test_none_numeric_value_means_no_filter():
    """A None numeric value should not filter (all rows pass for that column)."""
    df = build_test_inventory()
    result = apply_hard_filters(df, {"ram_gb_min": None, "price_usd_max": None})
    assert len(result) == len(df)


def test_multiple_numeric_filters_on_different_columns():
    """Multiple numeric filters on different columns are combined with AND."""
    df = build_test_inventory()
    # ram_gb_min: 10 (includes 16, 24, 256, and NaN rows are excluded)
    # AND price_usd_min: 500 (includes 800, 2500, 3000, 5000, 7000)
    # Expected intersection: item_1 (256, 5000), item_6 (24, 2500)
    result = apply_hard_filters(df, {"ram_gb_min": 10.0, "price_usd_min": 500.0})
    assert len(result) == 2
    assert set(result["item_id"].tolist()) == {"item_1", "item_6"}


def test_vendor_categorical_filter():
    """Test categorical filtering on the vendor column."""
    df = build_test_inventory()
    # vendor: ["Dell", "Intel"]
    result = apply_hard_filters(df, {"vendor": ["Dell", "Intel"]})
    assert len(result) == 2
    assert set(result["item_id"].tolist()) == {"item_1", "item_6"}


def test_form_factor_categorical_filter():
    """Test categorical filtering on the form_factor column."""
    df = build_test_inventory()
    # form_factor: ["2U", "Rack"]
    result = apply_hard_filters(df, {"form_factor": ["2U", "Rack"]})
    assert len(result) == 2
    assert set(result["item_id"].tolist()) == {"item_1", "item_4"}


def test_storage_numeric_filter_with_nan():
    """Test numeric filtering on a column with many NaN values (storage_tb)."""
    df = build_test_inventory()
    # storage_tb_min: 1 should include only rows with storage_tb >= 1 (excludes NaN)
    # Expected: item_1 (10), item_4 (2), item_5 (1)
    result = apply_hard_filters(df, {"storage_tb_min": 1.0})
    assert len(result) == 3
    assert set(result["item_id"].tolist()) == {"item_1", "item_4", "item_5"}


def test_cpu_cores_filter_with_mostly_nan():
    """Test numeric filtering on cpu_cores, which has mostly NaN values."""
    df = build_test_inventory()
    # cpu_cores_min: 10 should include only rows with cpu_cores >= 10 (excludes NaN)
    # Expected: item_1 (32), item_5 (5120), item_6 (24)
    result = apply_hard_filters(df, {"cpu_cores_min": 10.0})
    assert len(result) == 3
    assert set(result["item_id"].tolist()) == {"item_1", "item_5", "item_6"}


def test_detect_filter_columns_on_raw_inventory():
    """Auto-detected columns should match expected numeric/categorical split on raw inventory."""
    df = build_test_inventory()
    numeric_columns, categorical_columns = detect_filter_columns(df)

    assert numeric_columns == ["cpu_cores", "power_watts", "price_usd", "ram_gb", "storage_tb"]
    assert categorical_columns == ["category", "form_factor", "in_stock", "vendor"]

    excluded = {"item_id", "name", "model_number", "description"}
    assert excluded.isdisjoint(numeric_columns)
    assert excluded.isdisjoint(categorical_columns)


def test_detect_filter_columns_excludes_row_idx_and_search_text():
    """row_idx and search_text (added by load_inventory) should be excluded from detection."""
    from src.data import load_inventory

    df = load_inventory()
    numeric_columns, categorical_columns = detect_filter_columns(df)

    assert "row_idx" not in numeric_columns
    assert "row_idx" not in categorical_columns
    assert "search_text" not in numeric_columns
    assert "search_text" not in categorical_columns


def test_detect_filter_columns_excludes_high_cardinality_object_column():
    """Object columns with more distinct values than the cardinality limit are excluded."""
    num_rows = config.CATEGORICAL_CARDINALITY_LIMIT + 1
    df = pd.DataFrame({
        "category": ["Server"] * num_rows,
        "free_text_field": [f"unique value {i}" for i in range(num_rows)],
    })

    numeric_columns, categorical_columns = detect_filter_columns(df)

    assert "free_text_field" not in numeric_columns
    assert "free_text_field" not in categorical_columns
    assert categorical_columns == ["category"]
