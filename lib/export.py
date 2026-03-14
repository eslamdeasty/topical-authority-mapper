"""
Export clusters and unclustered to CSV and XLSX.
"""
from __future__ import annotations

import io
from typing import Any, List

import pandas as pd

from lib.refine import RefinedCluster


def _members_rows(
    refined: List[RefinedCluster],
    id_to_url: List[str],
    id_to_title: List[str],
) -> List[dict]:
    rows = []
    for rc in refined:
        for m in rc.members:
            rows.append({
                "cluster_id": rc.label,
                "url": id_to_url[m.index] if m.index < len(id_to_url) else "",
                "title": id_to_title[m.index] if m.index < len(id_to_title) else "",
                "similarity_to_centroid": round(m.similarity_to_centroid, 4),
                "cluster_confidence": round(rc.confidence, 4),
            })
    return rows


def _summary_rows(refined: List[RefinedCluster], labels: List[str]) -> List[dict]:
    return [
        {
            "cluster_id": rc.label,
            "label": labels[rc.label] if rc.label < len(labels) else f"Cluster {rc.label}",
            "size": rc.size,
            "avg_similarity": round(rc.avg_similarity, 4),
            "confidence": round(rc.confidence, 4),
        }
        for rc in refined
    ]


def export_csv(
    refined: List[RefinedCluster],
    unclustered_indices: List[int],
    id_to_url: List[str],
    id_to_title: List[str],
    cluster_labels: List[str],
) -> str:
    """Single CSV: cluster summary, then members, then unclustered."""
    lines = ["cluster_id,label,url,title,similarity_to_centroid,cluster_confidence,status"]
    for rc in refined:
        label = cluster_labels[rc.label] if rc.label < len(cluster_labels) else f"Cluster {rc.label}"
        for m in rc.members:
            url = id_to_url[m.index] if m.index < len(id_to_url) else ""
            title = (id_to_title[m.index] if m.index < len(id_to_title) else "").replace('"', '""')
            lines.append(f'{rc.label},"{label}","{url}","{title}",{m.similarity_to_centroid:.4f},{rc.confidence:.4f},member')
    for i in unclustered_indices:
        url = id_to_url[i] if i < len(id_to_url) else ""
        title = (id_to_title[i] if i < len(id_to_title) else "").replace('"', '""')
        lines.append(f'-1,"","{url}","{title}",,,"unclustered"')
    return "\n".join(lines)


def export_xlsx(
    refined: List[RefinedCluster],
    unclustered_indices: List[int],
    id_to_url: List[str],
    id_to_title: List[str],
    cluster_labels: List[str],
) -> bytes:
    """XLSX with 3 sheets: Cluster summary, Cluster members, Unclustered."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as w:
        summary = _summary_rows(refined, cluster_labels)
        pd.DataFrame(summary).to_excel(w, sheet_name="Cluster summary", index=False)
        members = _members_rows(refined, id_to_url, id_to_title)
        pd.DataFrame(members).to_excel(w, sheet_name="Cluster members", index=False)
        unclustered = [
            {
                "url": id_to_url[i] if i < len(id_to_url) else "",
                "title": id_to_title[i] if i < len(id_to_title) else "",
            }
            for i in unclustered_indices
        ]
        pd.DataFrame(unclustered).to_excel(w, sheet_name="Unclustered", index=False)
    return buffer.getvalue()
