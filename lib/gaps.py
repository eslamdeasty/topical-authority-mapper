"""
Optional gap detection: repeated template patterns, suggest missing siblings when evidence is strong.
Heuristic only; strict confidence rules.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

from lib.labeling import tokenize_normalized


def detect_template_pattern(titles: List[str]) -> Optional[str]:
    """
    If many titles share same pattern (e.g. "X for 2024"), return a regex-like pattern string.
    Only when evidence is strong (many titles, high overlap).
    """
    if len(titles) < 5:
        return None
    tokens_list = [tokenize_normalized(t) for t in titles]
    if not tokens_list:
        return None
    # Find common prefix/suffix token runs
    common_prefix: List[str] = []
    for i in range(min(len(t) for t in tokens_list)):
        cand = tokens_list[0][i]
        if all(t[i] == cand for t in tokens_list):
            common_prefix.append(cand)
        else:
            break
    common_suffix: List[str] = []
    min_len = min(len(t) for t in tokens_list)
    for i in range(1, min_len + 1):
        cand = tokens_list[0][-i]
        if all(t[-i] == cand for t in tokens_list):
            common_suffix.append(cand)
        else:
            break
    common_suffix.reverse()
    if len(common_prefix) >= 2 or len(common_suffix) >= 2:
        return " ".join(common_prefix) + " ... " + " ".join(common_suffix)
    return None


def suggest_missing_siblings(
    cluster_titles: List[str],
    min_titles: int = 8,
    pattern_strength: float = 0.6,
) -> List[str]:
    """
    When template is strong, suggest placeholder "missing" sibling titles.
    Returns list of suggested placeholders (e.g. "Topic: [missing variant]").
    Only when strict confidence: many titles and clear pattern.
    """
    if len(cluster_titles) < min_titles:
        return []
    pattern = detect_template_pattern(cluster_titles)
    if not pattern:
        return []
    # Simple suggestion: one placeholder
    return [f"Suggested: [missing sibling for pattern: {pattern}]"]
