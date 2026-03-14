"""
Milestone 2: Title extraction and suffix stripping tests.
Uses inline HTML; no network. Concurrency is enforced by semaphore + executor.
"""
import pytest
from unittest.mock import Mock, patch

from lib.extraction import (
    extract_titles,
    _extract_title_from_html,
    _detect_suffix_candidates,
    _strip_suffix,
)

HTML_WITH_TITLE = b"""<!DOCTYPE html><html><head><title>My Article Title</title></head><body></body></html>"""
HTML_WITH_OG_TITLE = b"""<!DOCTYPE html><html><head>
<meta property="og:title" content="OG Title Here" />
<title>Fallback Title</title>
</head><body></body></html>"""
HTML_NON_HTML = b"Not HTML at all"
HTML_EMPTY_TITLE = b"""<!DOCTYPE html><html><head><title></title></head><body></body></html>"""


def test_extract_title_from_html_title_tag():
    out = _extract_title_from_html(HTML_WITH_TITLE, "https://example.com", use_og_title=False)
    assert out == "My Article Title"


def test_extract_title_from_html_og_when_enabled():
    out = _extract_title_from_html(HTML_WITH_OG_TITLE, "https://example.com", use_og_title=True)
    assert out == "OG Title Here"


def test_extract_title_from_html_fallback_to_title_when_no_og():
    out = _extract_title_from_html(HTML_WITH_TITLE, "https://example.com", use_og_title=True)
    assert out == "My Article Title"


def test_extract_title_from_html_empty_title_returns_none():
    out = _extract_title_from_html(HTML_EMPTY_TITLE, "https://example.com", use_og_title=False)
    assert out is None or out == ""


def test_detect_suffix_candidates():
    titles = [
        "Python Tips | MyBlog",
        "JavaScript Guide | MyBlog",
        "React Hooks | MyBlog",
    ]
    cand = _detect_suffix_candidates(titles, min_count=2, min_ratio=0.2)
    assert "MyBlog" in cand


def test_detect_suffix_candidates_requires_min_count():
    titles = ["Python | RareSuffix", "JavaScript Guide"]
    cand = _detect_suffix_candidates(titles, min_count=2, min_ratio=0.1)
    assert "RareSuffix" not in cand or len(cand) == 0


def test_strip_suffix():
    cleaned = _strip_suffix("Python Tips | MyBlog", ["MyBlog"])
    assert cleaned == "Python Tips"


def test_strip_suffix_no_match():
    cleaned = _strip_suffix("Python Tips", ["OtherSite"])
    assert cleaned == "Python Tips"


@patch("lib.extraction._fetch_html")
def test_extract_titles_returns_triples(mock_fetch):
    mock_fetch.return_value = HTML_WITH_TITLE
    results = extract_titles(
        ["https://example.com/1"],
        concurrency=1,
        strip_brand_suffix=False,
    )
    assert len(results) == 1
    url, orig, cleaned = results[0]
    assert url == "https://example.com/1"
    assert orig == "My Article Title"
    assert cleaned == "My Article Title"


@patch("lib.extraction._fetch_html")
def test_extract_titles_preserves_url_order(mock_fetch):
    mock_fetch.return_value = HTML_WITH_TITLE
    urls = ["https://example.com/c", "https://example.com/a", "https://example.com/b"]
    results = extract_titles(urls, concurrency=3, strip_brand_suffix=False)
    assert [r[0] for r in results] == urls


@patch("lib.extraction._fetch_html")
def test_extract_titles_failed_fetch_returns_empty_title(mock_fetch):
    mock_fetch.return_value = None
    results = extract_titles(["https://example.com/1"], concurrency=1)
    assert len(results) == 1
    assert results[0][1] == ""
    assert results[0][2] == ""
