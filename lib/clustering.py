"""
Connected components clustering from top-k neighbor graph.
Edges (i, j) when similarity >= edge_threshold. No full O(N^2) matrix.
"""
from __future__ import annotations

from typing import List, Set, Tuple

# DSU (Disjoint Set Union) for connected components
class DSU:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x: int, y: int) -> None:
        px, py = self.find(x), self.find(y)
        if px == py:
            return
        if self.rank[px] < self.rank[py]:
            px, py = py, px
        self.parent[py] = px
        if self.rank[px] == self.rank[py]:
            self.rank[px] += 1


def connected_components_from_edges(
    n: int,
    edge_list: List[Tuple[int, int]],
) -> List[List[int]]:
    """
    Given number of nodes n and list of undirected edges (i, j),
    return list of components (each component is list of node indices).
    Deterministic order (by min node id per component, then sorted members).
    """
    dsu = DSU(n)
    for i, j in edge_list:
        if 0 <= i < n and 0 <= j < n:
            dsu.union(i, j)
    # Group by root
    comp_id: dict[int, List[int]] = {}
    for i in range(n):
        r = dsu.find(i)
        comp_id.setdefault(r, []).append(i)
    components = [sorted(members) for members in comp_id.values()]
    components.sort(key=lambda c: min(c))
    return components


def neighbor_edges_above_threshold(
    neighbor_lists: List[List[Tuple[int, float]]],
    edge_threshold: float,
) -> List[Tuple[int, int]]:
    """
    From top-k neighbor lists, build undirected edges (i, j) where sim >= edge_threshold.
    Each edge included once (i < j).
    """
    edges: Set[Tuple[int, int]] = set()
    for i, row in enumerate(neighbor_lists):
        for j, sim in row:
            if sim >= edge_threshold:
                a, b = min(i, j), max(i, j)
                edges.add((a, b))
    return sorted(edges)


def cluster_from_neighbors(
    n: int,
    neighbor_lists: List[List[Tuple[int, float]]],
    edge_threshold: float,
) -> List[List[int]]:
    """
    Build edges from neighbor lists (sim >= edge_threshold), then connected components.
    Returns list of components (each list of indices).
    """
    edges = neighbor_edges_above_threshold(neighbor_lists, edge_threshold)
    return connected_components_from_edges(n, edges)
