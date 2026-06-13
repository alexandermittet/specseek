"""Shared configuration and constants for the SpecSeek search pipeline."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = DATA_DIR / ".cache"
SAMPLE_INVENTORY_PATH = DATA_DIR / "sample_inventory.xlsx"
FEEDBACK_LOG_PATH = DATA_DIR / "feedback.jsonl"

# Stage 1 (rough sort): fast bi-encoder over the whole filtered catalog.
BIENCODER_MODEL = "BAAI/bge-small-en-v1.5"

# BGE models are trained to use this instruction prefix on queries (not on
# indexed documents) for retrieval tasks; it measurably improves ranking quality.
BIENCODER_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Reciprocal Rank Fusion constant used to combine BM25 (lexical) and bi-encoder
# (semantic) rankings in Stage 1. Standard default from the RRF literature;
# larger values flatten the influence of rank position.
RRF_K = 60

# Stage 2 (fine sort): slower, more accurate cross-encoder over the Stage 1 shortlist.
CROSSENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Funnel sizes: all (filtered) -> top_n (Stage 1) -> top_k (Stage 2, final results).
DEFAULT_TOP_N = 100
DEFAULT_TOP_K = 10

# Columns concatenated to build the text used for embedding and reranking.
SEARCH_TEXT_COLUMNS = ["name", "category", "vendor", "model_number", "description"]

# Columns excluded from auto-detected hard filters: identifiers and free-text
# fields that shouldn't become numeric ranges or multiselects.
FILTER_EXCLUDE_COLUMNS = ["row_idx", "item_id", "name", "model_number", "description", "search_text"]

# Maximum number of distinct values a string-dtype column can have to still
# be treated as a categorical hard filter (multiselect) rather than skipped.
CATEGORICAL_CARDINALITY_LIMIT = 50

# Human-friendly labels for auto-detected filter columns whose default
# `.replace("_", " ").title()` rendering reads poorly (e.g. "Ram Gb").
FILTER_LABEL_OVERRIDES = {
    "ram_gb": "RAM (GB)",
    "storage_tb": "Storage (TB)",
    "cpu_cores": "CPU Cores",
    "price_usd": "Price (USD)",
    "power_watts": "Power (W)",
    "form_factor": "Form Factor",
    "in_stock": "In Stock",
}

# Full set of columns expected in the inventory spreadsheet.
INVENTORY_COLUMNS = [
    "item_id",
    "name",
    "category",
    "vendor",
    "model_number",
    "description",
    "ram_gb",
    "storage_tb",
    "cpu_cores",
    "form_factor",
    "price_usd",
    "power_watts",
    "in_stock",
]
