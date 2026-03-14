"""
Parent topic labeling from shared tokens/ngrams (no LLM).
Representative title = closest to centroid. Deterministic labels.
"""
from __future__ import annotations

import re
from typing import List, Optional, Set, Tuple

import numpy as np

# Simple stopwords (expand as needed)
STOPWORDS: Set[str] = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by",
    "ال", "في", "من", "على", "إلى", "عن", "مع", "هذا", "هذه", "ذلك", "هؤلاء",
}


def tokenize_normalized(text: str) -> List[str]:
    """Split on non-alphanumeric, lowercase, drop empty and stopwords."""
    if not text:
        return []
    tokens = re.findall(r"[\w\u0600-\u06FF]+", text.lower())
    return [t for t in tokens if t and t not in STOPWORDS and len(t) > 1]


def shared_tokens(titles: List[str], min_share_ratio: float = 0.3) -> List[str]:
    """Tokens that appear in at least min_share_ratio of titles."""
    if not titles:
        return []
    token_counts: dict[str, int] = {}
    for t in titles:
        for tok in set(tokenize_normalized(t)):
            token_counts[tok] = token_counts.get(tok, 0) + 1
    n = len(titles)
    threshold = max(1, int(n * min_share_ratio))
    return [tok for tok, c in token_counts.items() if c >= threshold]


def representative_title(
    titles: List[str],
    indices: List[int],
    vectors: Optional[np.ndarray],
    centroid: Optional[np.ndarray],
) -> str:
    """Title among indices whose embedding is closest to centroid."""
    if not indices or vectors is None or centroid is None or len(vectors) == 0:
        return titles[indices[0]] if indices and indices[0] < len(titles) else ""
    best_idx = indices[0]
    best_sim = np.dot(vectors[indices[0]], centroid)
    for i in indices[1:]:
        if i < vectors.shape[0]:
            s = np.dot(vectors[i], centroid)
            if s > best_sim:
                best_sim = s
                best_idx = i
    return titles[best_idx] if best_idx < len(titles) else ""


def make_label(
    titles: List[str],
    indices: List[int],
    vectors: Optional[np.ndarray],
    centroid: Optional[np.ndarray],
    shared: List[str],
    rep_title: Optional[str] = None,
) -> Tuple[str, float]:
    """
    Build readable label: shared phrase or "Cluster: <rep phrase>".
    Returns (label_string, confidence).
    """
    if rep_title is None and indices and (vectors is not None and centroid is not None):
        rep_title = representative_title(titles, indices, vectors, centroid)
    if not rep_title and indices:
        rep_title = titles[indices[0]] if indices[0] < len(titles) else "Cluster"
    if not rep_title:
        return "Cluster: (empty)", 0.0
    # Preserve year if shared
    year_match = re.search(r"\b(19|20)\d{2}\b", rep_title)
    year_str = year_match.group(0) if year_match else None
    if shared:
        phrase = " ".join(sorted(shared)[:5])
        if year_str and year_str not in phrase:
            phrase = f"{phrase} ({year_str})"
        confidence = min(1.0, 0.5 + 0.1 * len(shared))
        return phrase, confidence
    short = rep_title[:60] + "..." if len(rep_title) > 60 else rep_title
    if year_str:
        short = f"{short} ({year_str})" if year_str not in short else short
    return f"Cluster: {short}", 0.4


def low_confidence_badge(confidence: float) -> bool:
    """True if label should get a low-confidence badge."""
    return confidence < 0.5
