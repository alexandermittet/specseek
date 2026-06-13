"""Embedding index for semantic search over hardware inventory."""

import hashlib
import re

import numpy as np
import pandas as pd
from pathlib import Path
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src import config


def _tokenize(text: str) -> list[str]:
    """Lowercase word tokenizer used for BM25 lexical matching."""
    return re.findall(r"\w+", text.lower())


def _reciprocal_rank_fusion(*score_arrays: np.ndarray, k: int = config.RRF_K) -> np.ndarray:
    """Combine multiple score arrays via Reciprocal Rank Fusion.

    Each array is converted to ranks (1 = best) independently, since BM25 and
    cosine-similarity scores live on different scales and aren't directly
    comparable. RRF lets either signal alone surface a strong match.
    """
    combined = np.zeros_like(score_arrays[0], dtype=float)
    for scores in score_arrays:
        ranks = pd.Series(-np.asarray(scores)).rank(method="min").to_numpy()
        combined += 1.0 / (k + ranks)
    return combined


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
        """Rank a filtered subset of inventory rows by a hybrid of semantic and lexical relevance.

        Combines bi-encoder cosine similarity (catches paraphrases / meaning,
        e.g. "fast storage" -> "NVMe SSD") with BM25 (catches exact tokens like
        model numbers, e.g. "R640") via Reciprocal Rank Fusion, so either signal
        alone is enough to surface a strong match.
        """
        # Semantic similarity: embed the query with BGE's retrieval instruction prefix
        query_emb = self.model.encode(
            [config.BIENCODER_QUERY_PREFIX + query],
            normalize_embeddings=True,
            convert_to_numpy=True
        )[0]
        sub_embeddings = embeddings[df["row_idx"].values]
        semantic_scores = sub_embeddings @ query_emb

        # Lexical relevance: BM25 over the filtered candidate set's search_text
        tokenized_corpus = [_tokenize(text) for text in df["search_text"].tolist()]
        bm25 = BM25Okapi(tokenized_corpus)
        bm25_scores = np.asarray(bm25.get_scores(_tokenize(query)))

        # Combine and sort
        result = df.copy()
        result["stage1_semantic_score"] = semantic_scores
        result["stage1_bm25_score"] = bm25_scores
        result["stage1_score"] = _reciprocal_rank_fusion(semantic_scores, bm25_scores)
        result = result.sort_values("stage1_score", ascending=False)

        return result.head(top_n)
