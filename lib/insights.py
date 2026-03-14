"""
Actionable insights from clustering outputs: unclustered count, huge clusters, low confidence.
"""
from __future__ import annotations

from typing import List

from lib.refine import RefinedCluster


def generate_insights(
    refined: List[RefinedCluster],
    unclustered_count: int,
    total: int,
) -> List[str]:
    insights = []
    if total == 0:
        return ["No items to analyze."]
    unclustered_ratio = unclustered_count / total
    if unclustered_ratio > 0.4:
        insights.append(
            f"High proportion of unclustered items ({unclustered_count}/{total}). "
            "Consider lowering edge threshold or using QUALITY embeddings."
        )
    elif unclustered_ratio > 0.2:
        insights.append(
            f"Moderate unclustered count ({unclustered_count}). "
            "You may try a more aggressive threshold preset."
        )
    huge = [rc for rc in refined if rc.size > 50]
    if huge:
        insights.append(
            f"{len(huge)} cluster(s) are very large (e.g. {max(rc.size for rc in huge)} members). "
            "Consider splitting by a higher edge threshold."
        )
    low_conf = [rc for rc in refined if rc.confidence < 0.5]
    if low_conf:
        insights.append(
            f"{len(low_conf)} cluster(s) have low confidence. "
            "Review their labels and consider merging or splitting."
        )
    if not insights:
        insights.append("Clustering looks balanced. No strong recommendations.")
    return insights
