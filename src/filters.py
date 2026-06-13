"""Hard-rule filtering module for inventory search."""

import pandas as pd
from src import config


def apply_hard_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """Apply hard filters (numeric min/max and categorical membership) to inventory DataFrame.

    filters dict may contain: col_min/col_max (numeric) or col (categorical list) for each column.
    """
    result = df.copy()

    # Apply numeric filters
    for col in config.NUMERIC_FILTER_COLUMNS:
        min_key = f"{col}_min"
        max_key = f"{col}_max"

        if min_key in filters and filters[min_key] is not None:
            result = result[result[col] >= filters[min_key]]

        if max_key in filters and filters[max_key] is not None:
            result = result[result[col] <= filters[max_key]]

    # Apply categorical filters
    for col in config.CATEGORICAL_FILTER_COLUMNS:
        if col in filters and filters[col]:
            result = result[result[col].isin(filters[col])]

    return result
