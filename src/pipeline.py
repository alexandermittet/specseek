"""
Three-stage search pipeline for hardware inventory:
  1. Hard filters (datacenter, model, specs, etc.)
  2. Stage 1: Bi-encoder rough sort (embedding similarity)
  3. Stage 2: Cross-encoder fine sort (semantic reranking)
"""

import pandas as pd
import numpy as np

from src import config
from src.explain import explain_match
from src.filters import apply_hard_filters
from src.index import EmbeddingIndex
from src.rerank import CrossEncoderReranker


def search(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    embedding_index: EmbeddingIndex,
    reranker: CrossEncoderReranker,
    query: str,
    filters: dict,
    top_n: int = config.DEFAULT_TOP_N,
    top_k: int = config.DEFAULT_TOP_K,
) -> pd.DataFrame:
    """
    Execute three-stage search over hardware inventory.

    Args:
        df: Full inventory DataFrame (with search_text column).
        embeddings: Precomputed embeddings (one per row in df).
        embedding_index: EmbeddingIndex instance for rough sorting.
        reranker: CrossEncoderReranker instance for fine sorting.
        query: Search query string.
        filters: Hard filter spec (e.g., {"datacenter": "us-east"}).
        top_n: Candidates to return from Stage 1 (default: config.DEFAULT_TOP_N).
        top_k: Final results to return after Stage 2 (default: config.DEFAULT_TOP_K).

    Returns:
        DataFrame with columns from df plus stage1_score, stage2_score, rank.
        Sorted descending by stage2_score (or stage1_score if no semantic search).
    """
    # Stage 0: Apply hard filters
    filtered = apply_hard_filters(df, filters)

    if filtered.empty:
        # Return empty result with consistent columns
        result = filtered.copy()
        result["stage1_score"] = pd.Series(dtype=float)
        result["stage2_score"] = pd.Series(dtype=float)
        result["rank"] = pd.Series(dtype=int)
        result["match_explanation"] = pd.Series(dtype=str)
        return result

    # Check for no-semantic-search fallback
    if query.strip() == "":
        result = filtered.head(top_k).copy()
        result["stage1_score"] = float("nan")
        result["stage2_score"] = float("nan")
        result["rank"] = range(1, len(result) + 1)
        result["match_explanation"] = ""
        return result

    # Stage 1: Bi-encoder rough sort (adds stage1_score column)
    rough = embedding_index.rough_sort(query, filtered, embeddings, top_n)

    # Stage 2: Cross-encoder fine sort (adds stage2_score column, returns top_k)
    final = reranker.fine_sort(query, rough, top_k)

    # Add rank (1-indexed, highest stage2_score = rank 1)
    final["rank"] = range(1, len(final) + 1)

    final["match_explanation"] = final.apply(lambda row: explain_match(query, row), axis=1)

    return final
