"""Persist user feedback on search results to a local JSON-lines log."""

import json
from datetime import datetime
from pathlib import Path

from src import config


def record_feedback(
    query: str,
    item_id: str,
    rank: int,
    rating: str,
    path: Path = config.FEEDBACK_LOG_PATH,
) -> None:
    """Append a single feedback event to the JSON-lines log at `path`.

    Each call writes one JSON object per line (JSON Lines format) with the
    fields `query`, `item_id`, `rank`, `rating`, and `timestamp` (the current
    local time as an ISO 8601 string). The parent directory is created if it
    does not already exist. This is intentionally append-only and does no
    aggregation or ranking-weight tuning — it just collects raw feedback for
    future analysis.

    Args:
        query: The search query the user ran.
        item_id: The `item_id` of the result being rated.
        rank: The 1-indexed rank of the result within the returned results.
        rating: Either `"up"` or `"down"`.
        path: Destination log file. Defaults to `config.FEEDBACK_LOG_PATH`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "query": query,
        "item_id": item_id,
        "rank": rank,
        "rating": rating,
        "timestamp": datetime.now().isoformat(),
    }
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")
