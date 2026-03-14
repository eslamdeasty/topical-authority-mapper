"""
Normalization for title text: general (spaces, punctuation) and Arabic-specific.
- Arabic: remove tashkeel (diacritics), tatweel (kashida), normalize أ/إ/آ -> ا, ى -> ي,
  normalize digits and punctuation variants.
- Keep both original and normalized; do not over-normalize (preserve meaning).
"""
from __future__ import annotations

import re
from typing import List

import unicodedata

# -----------------------------------------------------------------------------
# Arabic normalization
# -----------------------------------------------------------------------------
# Tashkeel / diacritics (remove for clustering)
ARABIC_DIACRITICS = re.compile(
    "[\u064B-\u0652\u0670]"  # Fatha, Damma, Kasra, Shadda, Sukun, etc.
)

# Tatweel (kashida U+0640)
TATWEEL = "\u0640"

# Alef variants -> plain alef
ALEF_VARIANTS = str.maketrans("\u0622\u0623\u0625", "\u0627\u0627\u0627")  # آ أ إ -> ا

# Alef Maksura -> Ya
ALEF_MAKSURA_TO_YA = str.maketrans("\u0649", "\u064A")  # ى -> ي

# Arabic punctuation / fullwidth variants (optional: normalize to ASCII equivalents for consistency)
ARABIC_COMMA = "\u060C"
ARABIC_SEMICOLON = "\u061B"
ARABIC_QUESTION = "\u061F"

# Western digits 0-9 -> Arabic-Indic ٠-٩ or vice versa: we normalize TO Western for consistency
ARABIC_INDIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
WESTERN_DIGITS = "0123456789"
ARABIC_TO_WESTERN_DIGITS = str.maketrans(ARABIC_INDIC_DIGITS, WESTERN_DIGITS)


def normalize_arabic(text: str) -> str:
    """
    Apply Arabic-specific normalization:
    - Remove tashkeel (diacritics).
    - Remove tatweel (kashida).
    - Normalize أ/إ/آ to ا.
    - Normalize ى to ي.
    - Normalize Arabic-Indic digits to Western.
    - Optionally normalize Arabic punctuation to Western (comma, etc.).
    Do not over-normalize: preserve letters and word boundaries.
    """
    if not text or not isinstance(text, str):
        return ""
    t = text.strip()
    t = ARABIC_DIACRITICS.sub("", t)
    t = t.replace(TATWEEL, "")
    t = t.translate(ALEF_VARIANTS)
    t = t.translate(ALEF_MAKSURA_TO_YA)
    t = t.translate(ARABIC_TO_WESTERN_DIGITS)
    # Arabic punctuation -> Western for consistency
    t = t.replace(ARABIC_COMMA, ",")
    t = t.replace(ARABIC_SEMICOLON, ";")
    t = t.replace(ARABIC_QUESTION, "?")
    return t


# -----------------------------------------------------------------------------
# General normalization
# -----------------------------------------------------------------------------
# Collapse multiple spaces/newlines/tabs to single space
MULTI_SPACE = re.compile(r"[\s\u00A0]+")

# Common separators (normalize to single space around for tokenization later)
SEPARATORS = re.compile(r"[\s\-–—\|]+")


def normalize_general(text: str) -> str:
    """
    General normalization: collapse whitespace, normalize separators to single space.
    Do not remove punctuation that carries meaning (e.g. "C++" stays).
    """
    if not text or not isinstance(text, str):
        return ""
    t = text.strip()
    t = MULTI_SPACE.sub(" ", t)
    t = SEPARATORS.sub(" ", t)
    return t.strip()


def normalize_title(text: str, arabic: bool = True) -> str:
    """
    Full normalization: general first, then Arabic if requested.
    Returns normalized string; caller keeps original separately.
    """
    if not text:
        return ""
    t = normalize_general(text)
    if arabic:
        t = normalize_arabic(t)
    return t.strip()


def has_arabic_script(text: str) -> bool:
    """Return True if string contains any character in Arabic Unicode blocks."""
    if not text:
        return False
    for c in text:
        if "\u0600" <= c <= "\u06FF" or "\u0750" <= c <= "\u077F":
            return True
    return False


# Tokenizer for TF-IDF: word-level for Arabic + Latin (split on non-letters)
_RE_WORD = re.compile(r"[\w\u0600-\u06FF]+", re.UNICODE)


def tokenize_for_embedding(text: str) -> List[str]:
    """Split into words (Arabic + Latin). Used by TfidfVectorizer for better topic discrimination."""
    if not text:
        return []
    tokens = _RE_WORD.findall(text.lower())
    return [t for t in tokens if len(t) > 1]
