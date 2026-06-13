"""Shared configuration and constants for the SpecSeek search pipeline."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = DATA_DIR / ".cache"
SAMPLE_INVENTORY_PATH = DATA_DIR / "sample_inventory.xlsx"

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

# Numeric spec columns exposed as min/max hard filters in the UI.
NUMERIC_FILTER_COLUMNS = ["ram_gb", "storage_tb", "cpu_cores", "price_usd", "power_watts"]

# Categorical columns exposed as multiselect hard filters in the UI.
CATEGORICAL_FILTER_COLUMNS = ["category", "vendor", "form_factor"]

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
