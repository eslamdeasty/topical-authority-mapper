"""
Milestone 3: Normalization (Arabic + general) unit tests.
Key transformations and do-not-over-normalize checks.
"""
import pytest

from lib.normalize import (
    normalize_arabic,
    normalize_general,
    normalize_title,
    has_arabic_script,
)


# -----------------------------------------------------------------------------
# General normalization
# -----------------------------------------------------------------------------
def test_normalize_general_collapse_spaces():
    assert normalize_general("  hello   world  ") == "hello world"


def test_normalize_general_separators_to_space():
    assert normalize_general("a|b–c—d") == "a b c d"


def test_normalize_general_empty():
    assert normalize_general("") == ""
    assert normalize_general("   ") == ""


# -----------------------------------------------------------------------------
# Arabic normalization
# -----------------------------------------------------------------------------
def test_normalize_arabic_removes_tashkeel():
    # Fatha, damma, kasra on letters
    t = "مَرْحَبًا"
    out = normalize_arabic(t)
    assert "َ" not in out and "ْ" not in out and "ً" not in out
    assert "مرحبا" in out or "مَرْحَبًا".replace("َ", "").replace("ْ", "").replace("ً", "") in out or len(out) < len(t)


def test_normalize_arabic_removes_tatweel():
    # Kashida U+0640
    t = "كلمة\u0640طويلة"
    out = normalize_arabic(t)
    assert "\u0640" not in out


def test_normalize_arabic_alef_variants_to_alef():
    # أ إ آ -> ا
    assert "\u0623" in "أ"  # Alef with hamza above
    out = normalize_arabic("أحمد إبراهيم آية")
    assert out.count("\u0627") >= 3  # plain alef appears (أ -> ا, إ -> ا, آ -> ا)


def test_normalize_arabic_alef_maksura_to_ya():
    # ى -> ي
    out = normalize_arabic("مصرى")
    assert "\u064A" in out  # ي
    assert "\u0649" not in out  # ى removed


def test_normalize_arabic_digits_to_western():
    # ٠١٢ -> 012
    t = "٠١٢٣"
    out = normalize_arabic(t)
    assert "0" in out and "1" in out and "2" in out and "3" in out


def test_normalize_arabic_empty():
    assert normalize_arabic("") == ""


# -----------------------------------------------------------------------------
# Full normalize_title
# -----------------------------------------------------------------------------
def test_normalize_title_deterministic():
    a = normalize_title("  Hello   World  ")
    b = normalize_title("  Hello   World  ")
    assert a == b
    assert a == "Hello World"


def test_normalize_title_arabic_combined():
    t = "  نصائح بايثون  "
    out = normalize_title(t, arabic=True)
    assert "  " not in out
    assert out.strip() == out


def test_do_not_over_normalize_preserve_letters():
    # Should not remove letters or merge different words
    t = "Python & JavaScript"
    out = normalize_general(t)
    assert "Python" in out and "JavaScript" in out


def test_do_not_over_normalize_preserve_meaning():
    # C++ or similar should not become empty
    t = "C++ tips"
    out = normalize_general(t)
    assert "C" in out and "tips" in out


def test_has_arabic_script():
    assert has_arabic_script("مرحبا") is True
    assert has_arabic_script("Hello") is False
    assert has_arabic_script("Hello مرحبا") is True
    assert has_arabic_script("") is False
