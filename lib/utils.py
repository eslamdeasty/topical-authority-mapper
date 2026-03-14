"""
Concurrency, retry/backoff, and safe HTTP session helpers.
"""
from __future__ import annotations

import logging
import time
import threading
from typing import Callable, TypeVar

import requests

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Defaults for extraction
DEFAULT_TIMEOUT = 15
DEFAULT_RETRIES = 2
DEFAULT_BACKOFF_FACTOR = 1.0
USER_AGENT = "TopicalAuthorityMapper/1.0 (streamlit)"


def safe_session(user_agent: str = USER_AGENT) -> requests.Session:
    """Return a requests.Session with safe defaults (User-Agent). Callers pass timeout per request."""
    s = requests.Session()
    s.headers.setdefault("User-Agent", user_agent)
    return s


def make_semaphore(max_concurrent: int) -> threading.Semaphore:
    """Return a semaphore to limit concurrent operations (e.g. HTTP fetches)."""
    return threading.Semaphore(max_concurrent)


def retry_with_backoff(
    fn: Callable[[], T],
    max_retries: int = DEFAULT_RETRIES,
    backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
    exc_types: tuple[type[Exception], ...] = (requests.RequestException, OSError),
) -> T:
    """
    Call fn(); on exception (from exc_types) retry with exponential backoff.
    Raises last exception after max_retries failures.
    """
    last: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except exc_types as e:
            last = e
            if attempt < max_retries:
                sleep = backoff_factor * (2 ** attempt)
                logger.debug("Retry in %.1fs after %s", sleep, e)
                time.sleep(sleep)
    raise last  # type: ignore[misc]
