"""Tests for the feedback logging module (no ML models needed)."""

import json

from src.feedback import record_feedback


def test_record_feedback_writes_valid_json_line(tmp_path):
    """A single call writes one line containing the expected fields."""
    path = tmp_path / "feedback.jsonl"
    record_feedback("high-memory server", "item_1", 1, "up", path=path)

    lines = path.read_text().splitlines()
    assert len(lines) == 1

    record = json.loads(lines[0])
    assert record["query"] == "high-memory server"
    assert record["item_id"] == "item_1"
    assert record["rank"] == 1
    assert record["rating"] == "up"
    assert "timestamp" in record


def test_record_feedback_appends_multiple_lines(tmp_path):
    """Multiple calls append additional, independently parseable lines."""
    path = tmp_path / "feedback.jsonl"
    record_feedback("query a", "item_1", 1, "up", path=path)
    record_feedback("query b", "item_2", 2, "down", path=path)

    lines = path.read_text().splitlines()
    assert len(lines) == 2

    records = [json.loads(line) for line in lines]
    assert records[0]["item_id"] == "item_1"
    assert records[0]["rating"] == "up"
    assert records[1]["item_id"] == "item_2"
    assert records[1]["rating"] == "down"


def test_record_feedback_creates_parent_directory(tmp_path):
    """The parent directory is created if it does not yet exist."""
    path = tmp_path / "nested" / "dir" / "feedback.jsonl"
    assert not path.parent.exists()

    record_feedback("query", "item_1", 1, "down", path=path)

    assert path.exists()
    record = json.loads(path.read_text().splitlines()[0])
    assert record["rating"] == "down"
