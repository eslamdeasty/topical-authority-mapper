"""
Title extraction from HTML with concurrency limit, timeout, retries.
- Extract og:title if enabled else <title>.
- Handle non-HTML responses.
- Brand suffix removal heuristic (high confidence only).
Returns (url, original_title, cleaned_title).
"""
from __future__ import annotations

import logging
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

import requests
from bs4 import BeautifulSoup

from lib.utils import DEFAULT_TIMEOUT, make_semaphore, retry_with_backoff, safe_session

logger = logging.getLogger(__name__)

DEFAULT_CONCURRENCY = 5
DEFAULT_RETRIES = 2
MIN_SUFFIX_COUNT = 3
MIN_SUFFIX_RATIO = 0.25
SUFFIX_SEPARATORS = re.compile(r"\s*[\|\-–—]\s*")


def _fetch_html(
    session: requests.Session,
    url: str,
    timeout: int,
    semaphore: Optional[threading.Semaphore],
) -> Optional[bytes]:
    def _get() -> Optional[bytes]:
        try:
            r = session.get(url, timeout=timeout)
            r.raise_for_status()
            ct = (r.headers.get("Content-Type") or "").lower()
            if "text/html" not in ct and "application/xhtml" not in ct:
                return None
            return r.content
        except requests.RequestException:
            return None

    if semaphore is not None:
        with semaphore:
            return retry_with_backoff(_get, max_retries=DEFAULT_RETRIES)
    return retry_with_backoff(_get, max_retries=DEFAULT_RETRIES)


def _extract_title_from_html(html: bytes, url: str, use_og_title: bool) -> Optional[str]:
    soup = BeautifulSoup(html, "lxml")
    if use_og_title:
        for meta in soup.find_all("meta"):
            prop = (meta.get("property") or meta.get("name") or "").strip().lower()
            if prop == "og:title":
                c = meta.get("content")
                if c and str(c).strip():
                    return str(c).strip()
    title_el = soup.find("title")
    if title_el and title_el.string:
        return str(title_el.string).strip()
    if title_el and title_el.get_text():
        return title_el.get_text().strip()
    return None


def _detect_suffix_candidates(titles: list[str], min_count: int, min_ratio: float) -> list[str]:
    """Return list of suffix strings that appear often (candidate brand suffixes)."""
    suffixes: list[str] = []
    for t in titles:
        if not t or not t.strip():
            continue
        parts = SUFFIX_SEPARATORS.split(t.strip())
        if len(parts) >= 2:
            last = parts[-1].strip()
            if last and len(last) < 80:
                suffixes.append(last)
    if not suffixes:
        return []
    total = len([t for t in titles if t and t.strip()])
    if total < 2:
        return []
    counter = Counter(suffixes)
    threshold = max(min_count, int(total * min_ratio))
    return [s for s, c in counter.most_common() if c >= threshold]


def _strip_suffix(title: str, suffix_candidates: list[str]) -> str:
    """Remove a known suffix from title (once, right side). High confidence only."""
    t = title.strip()
    for suf in suffix_candidates:
        if not suf or suf not in t:
            continue
        # Prefer stripping when suffix is at end (after separator)
        for sep in [" | ", " |", "| ", " - ", " – ", " — "]:
            if t.endswith(sep + suf):
                return t[: -len(sep) - len(suf)].strip()
            if t == suf:
                return t
        if t.endswith(suf):
            # Might be part of a word; only strip if preceded by separator
            idx = t.rfind(suf)
            if idx > 0 and t[idx - 1] in " |-–—":
                return t[:idx].strip().rstrip(" |-–—")
    return t


def extract_titles(
    urls: list[str],
    use_og_title: bool = True,
    timeout: int = DEFAULT_TIMEOUT,
    concurrency: int = DEFAULT_CONCURRENCY,
    session: Optional[requests.Session] = None,
    strip_brand_suffix: bool = True,
) -> list[tuple[str, str, str]]:
    """
    Fetch HTML for each URL (with concurrency limit), extract title.
    Returns list of (url, original_title, cleaned_title).
    Non-HTML or failed fetch -> original_title and cleaned_title empty string.
    """
    session = session or safe_session()
    semaphore = make_semaphore(concurrency) if concurrency > 0 else None
    results: list[tuple[str, str, str]] = []

    def task(url: str) -> tuple[str, str, str]:
        html = _fetch_html(session, url, timeout, semaphore)
        if html is None:
            return (url, "", "")
        raw = _extract_title_from_html(html, url, use_og_title)
        original = (raw or "").strip()
        return (url, original, original)

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as executor:
        futures = {executor.submit(task, url): url for url in urls}
        for fut in as_completed(futures):
            try:
                results.append(fut.result())
            except Exception as e:
                url = futures[fut]
                logger.warning("Task failed for %s: %s", url, e)
                results.append((url, "", ""))

    # Order by original URL order
    url_order = {u: i for i, u in enumerate(urls)}
    results.sort(key=lambda r: url_order.get(r[0], 999999))

    if strip_brand_suffix and results:
        titles_for_sample = [r[1] for r in results if r[1]]
        suffix_candidates = _detect_suffix_candidates(
            titles_for_sample, MIN_SUFFIX_COUNT, MIN_SUFFIX_RATIO
        )
        if suffix_candidates:
            new_results = []
            for url, orig, _ in results:
                cleaned = _strip_suffix(orig, suffix_candidates) if orig else ""
                new_results.append((url, orig, cleaned or orig))
            results = new_results
        else:
            # Ensure cleaned is set
            results = [(u, o, o) for u, o, _ in results]

    return results
