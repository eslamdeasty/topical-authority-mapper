"""
Milestone 1: Sitemap fetch and parse unit tests.
Uses sample sitemap XML strings (index + child). No network.
"""
import pytest
import requests
from unittest.mock import Mock, patch

from lib.sitemap import (
    fetch_urls_from_sitemap,
    _parse_sitemap_index,
    _parse_urlset,
    _is_sitemap_index,
    _is_urlset,
)

# -----------------------------------------------------------------------------
# Sample XML (no namespace)
# -----------------------------------------------------------------------------
SITEMAP_INDEX_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <sitemap>
    <loc>https://example.com/sitemap-posts.xml</loc>
  </sitemap>
  <sitemap>
    <loc>https://example.com/sitemap-pages.xml</loc>
  </sitemap>
</sitemapindex>
"""

SITEMAP_CHILD_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url>
    <loc>https://example.com/page1</loc>
  </url>
  <url>
    <loc>https://example.com/page2</loc>
  </url>
  <url>
    <loc>https://example.com/page1</loc>
  </url>
</urlset>
"""

SITEMAP_CHILD_2_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url>
    <loc>https://example.com/about</loc>
  </url>
  <url>
    <loc>https://example.com/contact</loc>
  </url>
</urlset>
"""

# No namespace (some producers omit it)
URLSET_NO_NS = b"""<?xml version="1.0"?>
<urlset>
  <url><loc>https://example.com/foo</loc></url>
  <url><loc>https://example.com/bar</loc></url>
</urlset>
"""


def test_is_sitemap_index():
    assert _is_sitemap_index(SITEMAP_INDEX_XML) is True
    assert _is_sitemap_index(SITEMAP_CHILD_XML) is False


def test_is_urlset():
    assert _is_urlset(SITEMAP_CHILD_XML) is True
    assert _is_urlset(SITEMAP_INDEX_XML) is False
    assert _is_urlset(URLSET_NO_NS) is True


def test_parse_sitemap_index():
    urls = _parse_sitemap_index(SITEMAP_INDEX_XML, "https://example.com/sitemap.xml")
    assert len(urls) == 2
    assert "https://example.com/sitemap-posts.xml" in urls
    assert "https://example.com/sitemap-pages.xml" in urls


def test_parse_urlset():
    urls = _parse_urlset(SITEMAP_CHILD_XML)
    assert len(urls) == 3  # includes duplicate page1
    assert "https://example.com/page1" in urls
    assert "https://example.com/page2" in urls


def test_parse_urlset_dedup_in_parser():
    # Our parser may return duplicates; fetch_urls_from_sitemap dedupes
    urls = _parse_urlset(SITEMAP_CHILD_XML)
    assert "https://example.com/page1" in urls


def test_parse_urlset_no_ns():
    urls = _parse_urlset(URLSET_NO_NS)
    assert "https://example.com/foo" in urls
    assert "https://example.com/bar" in urls


@patch("lib.sitemap._fetch_url")
def test_fetch_urls_from_sitemap_single_urlset(mock_fetch):
    mock_fetch.return_value = SITEMAP_CHILD_XML
    urls = fetch_urls_from_sitemap("https://example.com/sitemap.xml", session=requests.Session())
    assert len(urls) == 2  # deduped: page1 once, page2
    assert "https://example.com/page1" in urls
    assert "https://example.com/page2" in urls


@patch("lib.sitemap._fetch_url")
def test_fetch_urls_from_sitemap_index_resolves_children(mock_fetch):
    def side_effect(session, url, timeout=None):
        if "sitemap.xml" in url or "sitemapindex" in url:
            return SITEMAP_INDEX_XML
        if "sitemap-posts" in url:
            return SITEMAP_CHILD_XML
        if "sitemap-pages" in url:
            return SITEMAP_CHILD_2_XML
        return None

    mock_fetch.side_effect = side_effect
    urls = fetch_urls_from_sitemap("https://example.com/sitemap.xml", session=requests.Session())
    # Deduped: page1, page2, about, contact
    assert len(urls) == 4
    assert "https://example.com/page1" in urls
    assert "https://example.com/page2" in urls
    assert "https://example.com/about" in urls
    assert "https://example.com/contact" in urls


@patch("lib.sitemap._fetch_url")
def test_fetch_urls_from_sitemap_max_urls_cap(mock_fetch):
    mock_fetch.return_value = SITEMAP_CHILD_XML
    urls = fetch_urls_from_sitemap(
        "https://example.com/sitemap.xml", max_urls=1, session=requests.Session()
    )
    assert len(urls) == 1


@patch("lib.sitemap._fetch_url")
def test_fetch_urls_from_sitemap_partial_failure_warn_continue(mock_fetch):
    call_count = [0]

    def side_effect(session, url, timeout=None):
        call_count[0] += 1
        if call_count[0] == 1:
            return SITEMAP_INDEX_XML
        if "sitemap-posts" in url:
            return SITEMAP_CHILD_XML
        if "sitemap-pages" in url:
            return None  # simulate broken child
        return None

    mock_fetch.side_effect = side_effect
    urls = fetch_urls_from_sitemap("https://example.com/sitemap.xml", session=requests.Session())
    # Should still get URLs from the successful child (posts)
    assert len(urls) == 2
    assert "https://example.com/page1" in urls
    assert "https://example.com/page2" in urls
