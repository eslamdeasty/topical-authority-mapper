"""
Milestone 0: Minimal unit tests — fixtures exist, are valid JSON, and have expected shape.
"""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = ROOT / "fixtures"


def test_fixtures_dir_exists():
    assert FIXTURES_DIR.is_dir(), "fixtures/ directory must exist"


def test_english_titles_json_exists():
    path = FIXTURES_DIR / "english_titles.json"
    assert path.exists(), "fixtures/english_titles.json must exist"


def test_arabic_titles_json_exists():
    path = FIXTURES_DIR / "arabic_titles.json"
    assert path.exists(), "fixtures/arabic_titles.json must exist"


def test_english_titles_valid_json_and_shape():
    path = FIXTURES_DIR / "english_titles.json"
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    assert isinstance(data, list), "english_titles.json must be a list"
    for i, item in enumerate(data):
        assert isinstance(item, dict), f"Item {i} must be a dict"
        assert "url" in item, f"Item {i} must have 'url'"
        assert "title" in item, f"Item {i} must have 'title'"


def test_arabic_titles_valid_json_and_shape():
    path = FIXTURES_DIR / "arabic_titles.json"
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    assert isinstance(data, list), "arabic_titles.json must be a list"
    for i, item in enumerate(data):
        assert isinstance(item, dict), f"Item {i} must be a dict"
        assert "url" in item, f"Item {i} must have 'url'"
        assert "title" in item, f"Item {i} must have 'title'"
