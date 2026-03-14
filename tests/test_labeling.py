"""
Milestone 7: Labeling unit tests. Deterministic, no hallucination.
"""
import numpy as np
import pytest

from lib.labeling import (
    tokenize_normalized,
    shared_tokens,
    representative_title,
    make_label,
    low_confidence_badge,
)


def test_tokenize_normalized():
    tokens = tokenize_normalized("Hello World and Python")
    assert "hello" in tokens and "world" in tokens and "python" in tokens
    assert "and" not in tokens


def test_shared_tokens():
    titles = ["Python tips", "Python guide", "Python tutorial"]
    shared = shared_tokens(titles, min_share_ratio=0.3)
    assert "python" in shared


def test_representative_title():
    titles = ["Machine learning basics", "ML intro", "Machine learning guide"]
    vectors = np.array([[1, 0, 0], [0.9, 0.1, 0], [0.95, 0.05, 0]], dtype=np.float32)
    centroid = np.array([1, 0, 0], dtype=np.float32)
    rep = representative_title(titles, [0, 1, 2], vectors, centroid)
    assert rep in titles


def test_make_label_with_shared():
    titles = ["Python tips", "Python guide"]
    shared = ["python"]
    label, conf = make_label(titles, [0, 1], None, None, shared, rep_title="Python tips")
    assert "python" in label.lower()
    assert conf >= 0.5


def test_make_label_fallback():
    label, conf = make_label([], [], None, None, [], rep_title=None)
    assert "Cluster" in label or "empty" in label
    assert 0 <= conf <= 1


def test_low_confidence_badge():
    assert low_confidence_badge(0.3) is True
    assert low_confidence_badge(0.6) is False
