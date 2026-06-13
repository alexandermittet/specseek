"""Embedding index for semantic search over hardware inventory."""

import hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer

from src import config


class EmbeddingIndex:
    """Manages embeddings and semantic search via a bi-encoder model."""

    def __init__(self, model_name: str = config.BIENCODER_MODEL):
        """Initialize the embedding index with a SentenceTransformer model."""
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def build_or_load(self, df: pd.DataFrame, source_path: Path, cache_dir: Path = config.CACHE_DIR) -> np.ndarray:
        """Build or load cached embeddings for the inventory, indexed by row_idx."""
        # Compute MD5 hash of the source file
        with open(source_path, "rb") as f:
            file_hash = hashlib.md5(f.read()).hexdigest()

        # Prepare cache directory and file path. The model name is included so
        # switching embedding models can't silently load another model's cache.
        cache_dir.mkdir(parents=True, exist_ok=True)
        model_slug = self.model_name.replace("/", "_")
        cache_file = cache_dir / f"embeddings_{model_slug}_{file_hash}.npy"

        # Try to load from cache
        if cache_file.exists():
            embeddings = np.load(cache_file)
            if embeddings.shape[0] == len(df):
                return embeddings

        # Compute embeddings if not valid in cache
        texts = df["search_text"].tolist()
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )
        np.save(cache_file, embeddings)
        return embeddings

    def rough_sort(self, query: str, df: pd.DataFrame, embeddings: np.ndarray, top_n: int) -> pd.DataFrame:
        """Rank a filtered subset of inventory rows by cosine similarity to the query."""
        # Embed the query, using BGE's recommended retrieval instruction prefix
        query_emb = self.model.encode(
            [config.BIENCODER_QUERY_PREFIX + query],
            normalize_embeddings=True,
            convert_to_numpy=True
        )[0]

        # Select relevant embedding rows and compute similarities
        sub_embeddings = embeddings[df["row_idx"].values]
        similarities = sub_embeddings @ query_emb

        # Add score and sort
        result = df.copy()
        result["stage1_score"] = similarities
        result = result.sort_values("stage1_score", ascending=False)

        return result.head(top_n)
