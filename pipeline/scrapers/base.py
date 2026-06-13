"""Abstract base scraper with retry, rate-limit, and User-Agent rotation."""

from __future__ import annotations

import asyncio
import json
import random
import time
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from config import settings
from pipeline.models import DataRecord


class ScraperError(Exception):
    """Base exception for scraper errors."""


class RateLimitExceeded(ScraperError):
    """Rate limit was exceeded after retries."""


class ParseError(ScraperError):
    """Failed to parse the scraped content."""


class BaseScraper(ABC):
    """Abstract scraper with common HTTP logic.

    Subclasses must implement:
      - source_type: SourceType
      - rate_limit: float (seconds between requests)
      - async run() -> list[DataRecord]
    """

    source_type: str       # set by subclass
    rate_limit: float = 1.0  # seconds between requests

    def __init__(self) -> None:
        self._last_request: float = 0.0
        self._ua_pool: list[str] = settings.SCRAPER_USER_AGENTS
        self._client: httpx.AsyncClient | None = None

    # ------------------------------------------------------------------
    # Client
    # ------------------------------------------------------------------

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=settings.SCRAPER_TIMEOUT,
                follow_redirects=True,
                headers={"Accept-Language": "en-US,en;q=0.9,zh-CN;q=0.8,zh;q=0.7"},
            )
        return self._client

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    # ------------------------------------------------------------------
    # Rate limiting
    # ------------------------------------------------------------------

    async def _rate_limit(self) -> None:
        """Ensure minimum interval between requests."""
        now = time.monotonic()
        elapsed = now - self._last_request
        if elapsed < self.rate_limit:
            await asyncio.sleep(self.rate_limit - elapsed)
        self._last_request = time.monotonic()

    def _random_ua(self) -> str:
        return random.choice(self._ua_pool)

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------

    @retry(
        stop=stop_after_attempt(settings.SCRAPER_MAX_RETRIES),
        wait=wait_exponential(multiplier=1, min=1, max=16),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.HTTPStatusError)),
    )
    async def _get(self, url: str, **kwargs: Any) -> httpx.Response:
        """GET with retry, rate-limit, and random UA."""
        await self._rate_limit()
        client = await self._get_client()
        headers = kwargs.pop("headers", {})
        headers.setdefault("User-Agent", self._random_ua())
        response = await client.get(url, headers=headers, **kwargs)
        response.raise_for_status()
        return response

    @retry(
        stop=stop_after_attempt(settings.SCRAPER_MAX_RETRIES),
        wait=wait_exponential(multiplier=1, min=1, max=16),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.HTTPStatusError)),
    )
    async def _post(self, url: str, **kwargs: Any) -> httpx.Response:
        """POST with retry, rate-limit, and random UA."""
        await self._rate_limit()
        client = await self._get_client()
        headers = kwargs.pop("headers", {})
        headers.setdefault("User-Agent", self._random_ua())
        response = await client.post(url, headers=headers, **kwargs)
        response.raise_for_status()
        return response

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def _raw_path(self) -> Path:
        """Subdirectory under data/raw/ for this source."""
        p = settings.RAW_DIR / self.source_type
        p.mkdir(parents=True, exist_ok=True)
        return p

    def _save_raw(self, records: list[DataRecord]) -> Path:
        """Save scraped records as newline-delimited JSON. Returns file path."""
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        filepath = self._raw_path() / f"{ts}.jsonl"
        with open(filepath, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(rec.model_dump_json() + "\n")
        return filepath

    def _load_raw(self, filepath: Path | None = None) -> list[dict[str, Any]]:
        """Load raw records from the most recent dump (or a specific file)."""
        if filepath is None:
            files = sorted(self._raw_path().glob("*.jsonl"))
            if not files:
                return []
            filepath = files[-1]
        records: list[dict[str, Any]] = []
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    # ------------------------------------------------------------------
    # Abstract
    # ------------------------------------------------------------------

    @abstractmethod
    async def run(self) -> list[DataRecord]:
        """Execute the scrape. Returns list of typed records."""
        ...
