"""
Sitemap fetching and parsing.
- Fetch XML with timeouts/retries.
- Parse sitemap and sitemap index.
- Dedupe URLs, apply max_urls cap.
- On broken child sitemap: warn and continue.
"""
from __future__ import annotations

import logging
from typing import Optional

import requests
from defusedxml import ElementTree as ET

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 30
DEFAULT_RETRIES = 2
DEFAULT_MAX_URLS = 10_000
USER_AGENT = "TopicalAuthorityMapper/1.0 (streamlit)"


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.setdefault("User-Agent", USER_AGENT)
    return s


def _fetch_url(session: requests.Session, url: str, timeout: int = DEFAULT_TIMEOUT) -> Optional[bytes]:
    for attempt in range(DEFAULT_RETRIES + 1):
        try:
            r = session.get(url, timeout=timeout)
            r.raise_for_status()
            return r.content
        except requests.RequestException as e:
            logger.warning("Fetch attempt %s for %s: %s", attempt + 1, url, e)
            if attempt == DEFAULT_RETRIES:
                return None
    return None


def _parse_sitemap_index(content: bytes, base_url: str) -> list[str]:
    """Extract <loc> from sitemap index (child sitemap URLs)."""
    out: list[str] = []
    try:
        root = ET.fromstring(content)
    except ET.ParseError:
        return out
    for loc_el in root.findall(".//{http://www.sitemaps.org/schemas/sitemap/0.9}loc"):
        if loc_el.text:
            u = loc_el.text.strip()
            if u and u not in out:
                out.append(u)
    for loc_el in root.findall(".//loc"):
        if loc_el.text:
            u = loc_el.text.strip()
            if u and u not in out:
                out.append(u)
    return out


def _parse_urlset(content: bytes) -> list[str]:
    """Extract <loc> from <url> children. Returns list of page URLs."""
    out: list[str] = []
    try:
        root = ET.fromstring(content)
    except ET.ParseError:
        return out
    for loc_el in root.findall(".//{http://www.sitemaps.org/schemas/sitemap/0.9}loc"):
        if loc_el.text:
            out.append(loc_el.text.strip())
    for loc_el in root.findall(".//loc"):
        if loc_el.text:
            u = loc_el.text.strip()
            if u and u not in out:
                out.append(u)
    return out


def _is_sitemap_index(content: bytes) -> bool:
    return b"sitemapindex" in content.lower() or b"<sitemap>" in content.lower()


def _is_urlset(content: bytes) -> bool:
    return b"urlset" in content.lower() or b"<url>" in content.lower()


def fetch_urls_from_sitemap(
    sitemap_url: str,
    max_urls: int = DEFAULT_MAX_URLS,
    timeout: int = DEFAULT_TIMEOUT,
    session: Optional[requests.Session] = None,
) -> list[str]:
    """
    Fetch sitemap (or sitemap index), resolve child sitemaps, dedupe and cap URLs.
    On child fetch failure: log warning and continue.
    Returns list of page URLs (deduped, order preserved, capped at max_urls).
    """
    session = session or _session()
    seen: set[str] = set()
    result: list[str] = []
    to_fetch: list[str] = [sitemap_url]

    while to_fetch and len(result) < max_urls:
        url = to_fetch.pop(0)
        content = _fetch_url(session, url, timeout=timeout)
        if content is None:
            logger.warning("Failed to fetch sitemap (skipping): %s", url)
            continue

        if _is_sitemap_index(content):
            child_locs = _parse_sitemap_index(content, url)
            for loc in child_locs:
                if loc not in seen:
                    seen.add(loc)
                    to_fetch.append(loc)
            continue

        if _is_urlset(content):
            page_urls = _parse_urlset(content)
            for u in page_urls:
                if u not in seen and len(result) < max_urls:
                    seen.add(u)
                    result.append(u)
            continue

        logger.warning("Unknown sitemap format (skipping): %s", url)

    return result[:max_urls]
