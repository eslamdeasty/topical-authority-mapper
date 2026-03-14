"""
Cluster refinement: centroid, prune weak members, orphan assignment, metrics.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

# Presets: (edge_threshold, min_member_sim, strong_orphan_threshold, min_cluster_size)
# Stricter min_member_sim avoids mixing unrelated topics (e.g. economy + sports in one cluster).
PRESETS = {
    "strict": (0.42, 0.40, 0.42, 3),       # Only strong edges; members must match centroid well
    "conservative": (0.40, 0.36, 0.38, 3),
    "balanced": (0.36, 0.32, 0.34, 2),     # Raised from 0.25 so 0.25–0.35 sim members are pruned
    "aggressive": (0.28, 0.24, 0.26, 2),
}


@dataclass
class ClusterMember:
    index: int
    similarity_to_centroid: float
    in_cluster: bool  # False if pruned


@dataclass
class RefinedCluster:
    label: int  # cluster id
    members: List[ClusterMember]
    centroid: np.ndarray
    avg_similarity: float
    confidence: float
    size: int


def centroid(vectors: np.ndarray, indices: List[int]) -> np.ndarray:
    """Mean of vectors at indices, then L2-normalize."""
    if not indices:
        return np.zeros(vectors.shape[1], dtype=np.float32)
    v = vectors[indices].mean(axis=0).astype(np.float32)
    n = np.linalg.norm(v)
    if n > 0:
        v = v / n
    return v


def similarity_to_centroid(vectors: np.ndarray, idx: int, cen: np.ndarray) -> float:
    """Cosine similarity (dot product for normalized)."""
    return float(np.dot(vectors[idx], cen))


def refine_clusters(
    vectors: np.ndarray,
    components: List[List[int]],
    min_member_sim: float,
    strong_orphan_threshold: float,
    min_cluster_size: int,
) -> Tuple[List[RefinedCluster], List[int]]:
    """
    For each component: compute centroid, member similarities, prune weak members.
    Orphans (pruned or singleton): assign to nearest centroid if sim >= strong_orphan_threshold.
    Tiny clusters (after prune) can be merged into unclustered or left as-is; we leave as cluster if size >= min_cluster_size else treat as unclustered.
    Returns (refined_clusters, unclustered_indices).
    """
    orphans: List[int] = []
    refined: List[RefinedCluster] = []

    for label, comp in enumerate(components):
        if not comp:
            continue
        cen = centroid(vectors, comp)
        members_with_sim = [
            (i, similarity_to_centroid(vectors, i, cen))
            for i in comp
        ]
        kept = [(i, s) for i, s in members_with_sim if s >= min_member_sim]
        pruned = [i for i, s in members_with_sim if s < min_member_sim]
        if len(kept) < min_cluster_size:
            for i, _ in members_with_sim:
                orphans.append(i)
            continue
        orphans.extend(pruned)
        avg_sim = sum(s for _, s in kept) / len(kept)
        confidence = min(1.0, avg_sim * (0.7 + 0.3 * min(1.0, len(kept) / 20)))
        cluster_members = [
            ClusterMember(index=i, similarity_to_centroid=s, in_cluster=True)
            for i, s in kept
        ]
        refined.append(
            RefinedCluster(
                label=label,
                members=cluster_members,
                centroid=cen,
                avg_similarity=avg_sim,
                confidence=confidence,
                size=len(kept),
            )
        )

    still_unclustered: List[int] = []
    for i in orphans:
        best_label: Optional[int] = None
        best_sim = -1.0
        for rc in refined:
            sim = similarity_to_centroid(vectors, i, rc.centroid)
            if sim >= strong_orphan_threshold and sim > best_sim:
                best_sim = sim
                best_label = rc.label
        if best_label is not None:
            rc = next(r for r in refined if r.label == best_label)
            rc.members.append(ClusterMember(index=i, similarity_to_centroid=best_sim, in_cluster=True))
            rc.size += 1
            new_avg = (rc.avg_similarity * (rc.size - 1) + best_sim) / rc.size
            rc.avg_similarity = new_avg
            rc.confidence = min(1.0, new_avg * (0.7 + 0.3 * min(1.0, rc.size / 20)))
        else:
            still_unclustered.append(i)

    return refined, still_unclustered


def get_preset(name: str) -> Tuple[float, float, float, int]:
    """Return (edge_threshold, min_member_sim, strong_orphan_threshold, min_cluster_size)."""
    return PRESETS.get(name, PRESETS["balanced"])
