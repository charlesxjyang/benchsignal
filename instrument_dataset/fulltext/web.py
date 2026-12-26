"""Polite PDF downloads from arbitrary publisher and repository URLs (OpenAlex `pdf_url` links).

- Identifies itself honestly as a research crawler (no browser impersonation).
- Obeys robots.txt per host, and waits at least `min_interval_s` between requests to the same host.
- Accepts only real PDFs (checked by magic bytes, not the Content-Type header) up to a size cap.
Every attempt is returned as a record, so the acquisition success rate can be measured and reported.
"""

from __future__ import annotations

import threading
import time
import urllib.robotparser
from typing import Dict, Optional, Tuple
from urllib.parse import urlsplit

import requests

USER_AGENT = "instrument-dataset-research-crawler/0.1 (non-commercial text and data mining)"
MAX_BYTES = 60 * 1024 * 1024


def host_of(url: str) -> str:
    return (urlsplit(url).hostname or "").lower()


def looks_like_pdf(data: bytes) -> bool:
    return data.lstrip()[:5].startswith(b"%PDF")


class PoliteFetcher:
    def __init__(self, min_interval_s: float = 1.0, timeout: Tuple[float, float] = (10, 60)):
        self.min_interval_s = min_interval_s
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self._robots: Dict[str, Optional[urllib.robotparser.RobotFileParser]] = {}
        self._locks: Dict[str, threading.Lock] = {}
        self._last: Dict[str, float] = {}
        self._guard = threading.Lock()

    def _host_lock(self, host: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(host, threading.Lock())

    def _wait_turn(self, host: str) -> None:
        with self._host_lock(host):
            wait = self._last.get(host, 0.0) + self.min_interval_s - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last[host] = time.monotonic()

    def allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
        with self._host_lock(f"robots:{host}"):
            if host not in self._robots:
                parser = urllib.robotparser.RobotFileParser()
                try:
                    response = self.session.get(f"{parts.scheme}://{parts.netloc}/robots.txt", timeout=self.timeout)
                    parser.parse(response.text.splitlines() if response.status_code == 200 else [])
                    self._robots[host] = parser
                except requests.RequestException:
                    self._robots[host] = None  # unreachable robots.txt: treat as no restrictions
        parser = self._robots[host]
        return parser is None or parser.can_fetch(USER_AGENT, url)

    def fetch_pdf(self, url: str) -> Tuple[Optional[bytes], dict]:
        record = {"source": "url", "url": url, "host": host_of(url), "status": None, "bytes": 0, "ok": False, "error": None}
        if not self.allowed(url):
            record["error"] = "robots_disallowed"
            return None, record
        self._wait_turn(record["host"])
        try:
            with self.session.get(url, timeout=self.timeout, stream=True, allow_redirects=True) as response:
                record["status"] = response.status_code
                record["final_host"] = host_of(response.url)
                if response.status_code != 200:
                    record["error"] = f"http_{response.status_code}"
                    return None, record
                chunks, size = [], 0
                for chunk in response.iter_content(65536):
                    chunks.append(chunk)
                    size += len(chunk)
                    if size > MAX_BYTES:
                        record["error"] = "too_large"
                        return None, record
        except requests.RequestException as exc:
            record["error"] = type(exc).__name__
            return None, record
        data = b"".join(chunks)
        record["bytes"] = len(data)
        if not looks_like_pdf(data):
            record["error"] = "not_a_pdf"  # typically an HTML landing page, login wall or bot challenge
            return None, record
        record["ok"] = True
        return data, record
