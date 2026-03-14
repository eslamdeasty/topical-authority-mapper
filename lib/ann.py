"""
ANN index (hnswlib) and top-k neighbor graph construction.
No full O(N^2) similarity matrix: build index, query top_k per item, return (i, j, score).
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

# Defaults: top_k neighbors per item for graph edges
DEFAULT_TOP_K = 50
DEFAULT_EF_CONSTRUCTION = 200
DEFAULT_EF_SEARCH = 100
DEFAULT_M = 16


def _build_index_hnswlib(vectors: np.ndarray, dim: int, ef_construction: int, M: int):
    import hnswlib
    N = vectors.shape[0]
    index = hnswlib.Index(space="ip", dim=dim)
    index.init_index(max_elements=N, ef_construction=ef_construction, M=M)
    index.add_items(vectors, np.arange(N))
    return index


def build_index(
    vectors: np.ndarray,
    dim: int,
    ef_construction: int = DEFAULT_EF_CONSTRUCTION,
    M: int = DEFAULT_M,
):
    """
    Build index on L2-normalized vectors (inner product = cosine).
    Uses hnswlib if available, else sklearn NearestNeighbors.
    """
    try:
        return _build_index_hnswlib(vectors, dim, ef_construction, M)
    except ImportError:
        from sklearn.neighbors import NearestNeighbors
        N = vectors.shape[0]
        nn = NearestNeighbors(n_neighbors=min(DEFAULT_TOP_K + 1, N), metric="cosine", algorithm="brute")
        nn.fit(vectors)
        return nn


def get_top_k_neighbors(
    index,
    vectors: np.ndarray,
    top_k: int = DEFAULT_TOP_K,
    ef_search: int = DEFAULT_EF_SEARCH,
) -> List[List[Tuple[int, float]]]:
    """
    For each row in vectors, query index for top_k nearest neighbors (by inner product/cosine).
    Returns list of length N; each element is list of (neighbor_idx, similarity) tuples.
    """
    N = vectors.shape[0]
    k = min(top_k + 1, N)
    # sklearn fallback
    if hasattr(index, "kneighbors"):
        dists, labels = index.kneighbors(vectors, n_neighbors=k)
        # cosine distance = 1 - similarity; similarity = 1 - dist
        result = []
        for i in range(N):
            row = []
            for j, (label, d) in enumerate(zip(labels[i], dists[i])):
                idx = int(label)
                if idx == i:
                    continue
                sim = max(0.0, min(1.0, 1.0 - float(d)))
                row.append((idx, sim))
                if len(row) >= top_k:
                    break
            result.append(row)
        return result
    index.set_ef(ef_search)
    labels, distances = index.knn_query(vectors, k=k)
    # hnswlib with space="ip" returns higher-is-better; some builds return -distance, check
    # Standard hnswlib "ip" returns values as returned by index (inner product), so higher = more similar
    result: List[List[Tuple[int, float]]] = []
    for i in range(N):
        row_labels = labels[i]
        row_dists = distances[i]
        neighbors: List[Tuple[int, float]] = []
        for j, (label, sim) in enumerate(zip(row_labels, row_dists)):
            idx = int(label)
            if idx < 0:
                continue
            if idx == i:
                continue
            # Ensure similarity is in [0, 1] for normalized vectors (cosine)
            s = float(sim)
            if s < 0:
                s = 0.0
            if s > 1.0:
                s = 1.0
            neighbors.append((idx, s))
            if len(neighbors) >= top_k:
                break
        result.append(neighbors)
    return result


def build_neighbor_graph(
    vectors: np.ndarray,
    top_k: int = DEFAULT_TOP_K,
    ef_construction: int = DEFAULT_EF_CONSTRUCTION,
    ef_search: int = DEFAULT_EF_SEARCH,
    M: int = DEFAULT_M,
) -> Tuple[Optional[object], List[List[Tuple[int, float]]]]:
    """
    Build hnswlib index and compute top_k neighbors for each vector.
    Returns (index, neighbor_lists). index is None when N=0.
    vectors: (N, dim) float32, L2-normalized.
    """
    N, dim = vectors.shape
    if N == 0:
        return None, []
    index = build_index(vectors, dim, ef_construction=ef_construction, M=M)
    neighbors = get_top_k_neighbors(index, vectors, top_k=top_k, ef_search=ef_search)
    return index, neighbors
