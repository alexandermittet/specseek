"""Hard-rule filtering module for inventory search."""

import pandas as pd
from src import config


def apply_hard_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """Apply hard filters (numeric min/max and categorical membership) to inventory DataFrame.

    filters dict may contain: col_min/col_max (numeric) or col (categorical list) for each column.
    """
    result = df.copy()

    for key, value in filters.items():
        if value is None:
            continue

        if key.endswith("_min") and key[:-4] in df.columns:
            result = result[result[key[:-4]] >= value]
        elif key.endswith("_max") and key[:-4] in df.columns:
            result = result[result[key[:-4]] <= value]
        elif key in df.columns and value:
            result = result[result[key].isin(value)]

    return result


def detect_filter_columns(
    df: pd.DataFrame,
    exclude: list[str] | None = None,
    max_categories: int = config.CATEGORICAL_CARDINALITY_LIMIT,
) -> tuple[list[str], list[str]]:
    """Auto-detect numeric and categorical hard-filter columns from a DataFrame.

    Inspects the dtype (and, for object columns, the cardinality) of each
    column in `df` to decide whether it should be exposed as a numeric
    min/max filter or a categorical multiselect filter in the UI.

    Args:
        df: The inventory DataFrame to inspect.
        exclude: Column names to skip entirely (identifiers/free-text fields
            that shouldn't be filterable), e.g. "item_id", "description".
        max_categories: For string-dtype columns (object or pandas' string
            dtype), the maximum number of distinct non-null values allowed
            for the column to be treated as categorical. Columns exceeding
            this are skipped (treated as free text, e.g. long description
            fields).

    Returns:
        A tuple `(numeric_columns, categorical_columns)`, each sorted
        alphabetically:
        - `numeric_columns`: numeric-dtype columns (excluding bool).
        - `categorical_columns`: bool-dtype columns, plus string-dtype
          columns whose distinct value count is within `max_categories`.
    """
    if exclude is None:
        exclude = config.FILTER_EXCLUDE_COLUMNS

    numeric_columns = []
    categorical_columns = []

    for col in df.columns:
        if col in exclude:
            continue

        dtype = df[col].dtype

        if pd.api.types.is_bool_dtype(dtype):
            categorical_columns.append(col)
        elif pd.api.types.is_numeric_dtype(dtype):
            numeric_columns.append(col)
        elif pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
            if df[col].nunique(dropna=True) <= max_categories:
                categorical_columns.append(col)

    return sorted(numeric_columns), sorted(categorical_columns)


def filter_label(col: str) -> str:
    """Return a human-friendly sidebar label for an auto-detected filter column.

    Uses `config.FILTER_LABEL_OVERRIDES` for columns whose default
    title-cased rendering reads poorly (e.g. "Ram Gb" -> "RAM (GB)"),
    falling back to `col.replace("_", " ").title()` otherwise.
    """
    return config.FILTER_LABEL_OVERRIDES.get(col, col.replace("_", " ").title())
