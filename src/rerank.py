"""Cross-encoder reranking for fine-sorted semantic search results."""

import pandas as pd
from sentence_transformers import CrossEncoder

from src import config


class CrossEncoderReranker:
    """Cross-encoder model for reranking search results by semantic relevance."""

    def __init__(self, model_name: str = config.CROSSENCODER_MODEL):
        """Initialize the cross-encoder reranker with a pretrained model."""
        self.model = CrossEncoder(model_name)

    def fine_sort(self, query: str, df: pd.DataFrame, top_k: int) -> pd.DataFrame:
        """Score and rerank dataframe rows by cross-encoder relevance to query."""
        pairs = [[query, t] for t in df["search_text"]]
        scores = self.model.predict(pairs)

        df_copy = df.copy()
        df_copy["stage2_score"] = scores

        df_sorted = df_copy.sort_values("stage2_score", ascending=False)
        return df_sorted.head(top_k)
