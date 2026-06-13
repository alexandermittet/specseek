"""Load and preprocess inventory data from xlsx files."""

from pathlib import Path

import pandas as pd

from src import config


def load_inventory(path: Path = config.SAMPLE_INVENTORY_PATH) -> pd.DataFrame:
    """Load inventory from xlsx and add row_idx and search_text columns."""
    df = pd.read_excel(path, engine="openpyxl")

    # Reset index and add row_idx column for stable positional alignment
    df = df.reset_index(drop=True)
    df.insert(0, "row_idx", range(len(df)))

    # Build search_text by concatenating search columns and formatted specs
    def build_search_text(row):
        parts = []

        # Add base search columns
        for col in config.SEARCH_TEXT_COLUMNS:
            val = row[col]
            if pd.notna(val) and val != "":
                parts.append(str(val))

        # Add formatted spec columns
        if pd.notna(row["ram_gb"]):
            parts.append(f"RAM: {row['ram_gb']:g}GB")
        if pd.notna(row["storage_tb"]):
            parts.append(f"Storage: {row['storage_tb']:g}TB")
        if pd.notna(row["cpu_cores"]):
            parts.append(f"CPU Cores: {row['cpu_cores']:g}")
        if pd.notna(row["form_factor"]) and row["form_factor"] != "":
            parts.append(f"Form Factor: {row['form_factor']}")
        if pd.notna(row["price_usd"]):
            parts.append(f"Price: ${row['price_usd']:g}")
        if pd.notna(row["power_watts"]):
            parts.append(f"Power: {row['power_watts']:g}W")

        return " | ".join(parts)

    df["search_text"] = df.apply(build_search_text, axis=1)

    return df
