"""
Milestone 5: ANN index and top-k neighbor graph (no full NxN matrix).
"""
import numpy as np
import pytest

pytest.importorskip("hnswlib")

from lib.embeddings import _l2_normalize
from lib.ann import build_index, get_top_k_neighbors, build_neighbor_graph, DEFAULT_TOP_K


def test_build_index_and_query():
    np.random.seed(42)
    N, dim = 100, 32
    X = _l2_normalize(np.random.randn(N, dim).astype(np.float32))
    index = build_index(X, dim)
    neighbors = get_top_k_neighbors(index, X, top_k=10)
    assert len(neighbors) == N
    for i, row in enumerate(neighbors):
        assert len(row) <= 10
        for (j, sim) in row:
            assert 0 <= j < N
            assert j != i
            assert 0 <= sim <= 1.0 + 1e-5


def test_build_neighbor_graph_no_full_matrix():
    # Ensure we can run on 2k vectors without building 2k*2k matrix
    np.random.seed(43)
    N, dim = 500, 64
    X = _l2_normalize(np.random.randn(N, dim).astype(np.float32))
    index, neighbors = build_neighbor_graph(X, top_k=30)
    assert index is not None
    assert len(neighbors) == N
    assert all(len(row) <= 30 for row in neighbors)


def test_self_excluded_from_neighbors():
    np.random.seed(44)
    X = _l2_normalize(np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32))
    index, neighbors = build_neighbor_graph(X, top_k=3)
    for i, row in enumerate(neighbors):
        indices = [j for j, _ in row]
        assert i not in indices
