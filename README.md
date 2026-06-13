# SpecSeek

SpecSeek is a lightweight Python prototype for semantic + hard-rule search over a datacenter hardware inventory. It lets engineers search a master Excel parts catalog using free-text queries combined with hard spec constraints (e.g., "RAM >= 16GB"), returning a ranked top-K list of matching parts. This prototype bridges the gap between manual spreadsheet browsing and a smarter search experience.

Built for a datacenter-services company's engineering team, SpecSeek cuts down part-discovery time by combining semantic understanding (what engineers actually *mean*) with exact specification thresholds (what hardware *must* provide).

## Quickstart

### Setup

```bash
# Install dependencies via uv
uv sync

# Run the Streamlit search UI
uv run streamlit run app.py

# Run tests
uv run pytest

# (Optional) Regenerate the sample inventory
uv run python scripts/generate_sample_data.py
```

The search UI opens at `http://localhost:8501/`. Use the sidebar to apply hard filters (min/max RAM, storage, cores, price, power, category, vendor, form factor), adjust funnel sizes, and type a free-text query in the main search box.

## How Search Works

SpecSeek combines hard-rule filtering with a 2-stage semantic search funnel:

### Hard Filters
Numeric specs and categorical constraints are applied first to the entire catalog. Filter by:
- Min/max RAM, storage, CPU cores
- Max price and power
- Allowed categories (Server, CPU, RAM, GPU, etc.)
- Allowed vendors and form factors

This stage drastically shrinks the candidate pool.

### Stage 1: Hybrid Rough Sort (Bi-Encoder + BM25)
The filtered candidates are ranked by a hybrid of two signals, combined via Reciprocal Rank Fusion:
- **Semantic**: a `BAAI/bge-small-en-v1.5` bi-encoder embeds your free-text query and every item's `search_text` (embeddings are cached for speed), ranking by cosine similarity. This catches paraphrases and meaning (e.g. "fast storage" -> "NVMe SSD").
- **Lexical**: BM25 over tokenized `search_text` catches exact-token matches (model numbers, vendor names) that embeddings can miss.

The top N candidates are kept (default N=100, adjustable in the UI).

### Stage 2: Fine-Grained Reranking (Cross-Encoder)
A more powerful cross-encoder model (`cross-encoder/ms-marco-MiniLM-L-6-v2`) re-scores the shortlist from Stage 1 with much higher accuracy, and adds a short `match_explanation` for each result. Returns the final top K results (default K=10, adjustable).

This funnel approach keeps the UI responsive while ensuring top results are highly relevant.

## Inventory Schema

The inventory spreadsheet (`data/sample_inventory.xlsx`) follows this schema:

| Column | Type | Description |
|--------|------|-------------|
| `item_id` | str | Unique identifier |
| `name` | str | Product name |
| `category` | str | Category (Server, CPU, RAM, Storage, GPU, NIC, Switch, PSU) |
| `vendor` | str | Manufacturer |
| `model_number` | str | Model number |
| `description` | str | Short spec summary (used for semantic search) |
| `ram_gb` | float | RAM/VRAM capacity in GB (NaN if not applicable) |
| `storage_tb` | float | Storage capacity in TB (NaN if not applicable) |
| `cpu_cores` | float | CPU core count (NaN if not applicable) |
| `form_factor` | str | Form factor (e.g., 1U, 2U, PCIe, DIMM) |
| `price_usd` | float | Price in USD |
| `power_watts` | float | Power consumption in watts |
| `in_stock` | bool | Availability flag |

### Mapping Your Own Inventory

To use a real company spreadsheet:
1. Rename columns to match the schema above.
2. Ensure numeric columns (`ram_gb`, `storage_tb`, `cpu_cores`, `price_usd`, `power_watts`) are numeric (NaN for "not applicable" items).
3. Fill the `description` column with a short spec summary per row (e.g., "16GB DDR4 RAM, ECC") — this is what the semantic search indexes.
4. Pass your file to `src.data.load_inventory(path="/path/to/your/inventory.xlsx")` or replace `data/sample_inventory.xlsx` directly.

## Project Structure

```
specseek/
├── app.py                          # Streamlit UI entry point
├── src/
│   ├── config.py                   # Configuration (columns, model names, defaults)
│   ├── data.py                     # Load inventory from Excel
│   ├── filters.py                  # Hard filter logic
│   ├── index.py                    # Bi-encoder indexing & Stage 1 ranking
│   ├── rerank.py                   # Cross-encoder reranking (Stage 2)
│   └── pipeline.py                 # Orchestrates the 3-stage funnel
├── scripts/
│   └── generate_sample_data.py      # Generate synthetic sample inventory
├── tests/
│   ├── test_filters.py             # Test hard-filter logic
│   └── test_pipeline.py            # Test the full search pipeline
├── data/
│   ├── sample_inventory.xlsx        # Sample 65-item hardware catalog
│   └── .cache/                      # Cached embeddings (auto-created)
├── pyproject.toml                  # uv/pip dependencies
├── .python-version                 # Python 3.12 (pinned)
└── README.md                       # This file
```

## Dependencies & Compatibility

- **Python 3.12** — pinned in `.python-version`.
- **PyTorch compatibility**: `torch<2.3` is pinned because PyTorch 2.3+ dropped macOS x86_64 (Intel Mac) wheel support. If you're on Apple Silicon (M1/M2/M3), you can remove this constraint.
- **Version pins**: `sentence-transformers>=3.0,<4.0`, `transformers<4.50`, and `numpy>=1.26,<2.0` are pinned together — unbounded `sentence-transformers` resolves to a version requiring `transformers>=5` and `torch>=2.4` (conflicting with the pin above), and torch 2.2.2 requires numpy<2.0.
- **Core libraries**: pandas, openpyxl (Excel I/O), sentence-transformers (semantic models), numpy, streamlit (UI), anthropic (reserved for future LLM reranker — see ROADMAP.md).

Run `uv sync` to install all pinned versions.

## Notes

- This is a **v1 prototype**. See `ROADMAP.md` for planned features (LLM reranker, dynamic filter UI, result export, etc.).
- The sample inventory is synthetic; replace it with your real hardware catalog for production use.
- Embeddings are cached in `data/.cache/` — delete this folder to force a full re-index (takes ~30 seconds).
