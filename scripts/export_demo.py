"""Precompute search results for the static demo page.

Runs the real three-stage pipeline for a fixed set of demo queries and writes
the results as JSON to demo/demo_data.json, which demo/index.html embeds via
fetch. Re-run after changing the inventory, models, or demo queries:

    uv run python scripts/export_demo.py
"""

import json
from pathlib import Path

from src import config
from src.data import load_inventory
from src.index import EmbeddingIndex
from src.pipeline import search
from src.rerank import CrossEncoderReranker

DEMO_QUERIES = [
    "high-memory server for virtualization",
    "fast NVMe storage for a database",
    "low-power GPU for AI inference",
]

DISPLAY_COLS = [
    "rank", "name", "category", "vendor", "model_number",
    "ram_gb", "storage_tb", "cpu_cores", "form_factor",
    "price_usd", "power_watts", "in_stock",
    "stage1_score", "stage2_score", "match_explanation", "description",
]

OUT_PATH = Path(__file__).resolve().parent.parent / "demo" / "demo_data.json"


def main():
    df = load_inventory()
    index = EmbeddingIndex()
    embeddings = index.build_or_load(df, config.SAMPLE_INVENTORY_PATH, config.CACHE_DIR)
    reranker = CrossEncoderReranker()

    payload = {"inventory_size": len(df), "queries": []}
    for query in DEMO_QUERIES:
        results = search(df, embeddings, index, reranker, query, filters={}, top_k=20)
        rows = json.loads(results[DISPLAY_COLS].to_json(orient="records"))
        payload["queries"].append({"query": query, "results": rows})
        print(f"{query!r}: {len(rows)} results")

    inventory_cols = [c for c in DISPLAY_COLS if c not in ("rank", "stage1_score", "stage2_score", "match_explanation")]
    inventory_rows = json.loads(df.sort_values("name")[inventory_cols].to_json(orient="records"))
    payload["full_inventory"] = inventory_rows
    print(f"full_inventory: {len(inventory_rows)} rows")

    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=1))
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
