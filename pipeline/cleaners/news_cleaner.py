"""Cleaner for mining news articles — strip HTML, extract keywords, detect language."""

from __future__ import annotations

import logging

from pipeline.cleaners.base import BaseCleaner
from pipeline.models import DataRecord, NewsArticle

logger = logging.getLogger(__name__)


class NewsCleaner(BaseCleaner):
    """Clean and validate NewsArticle records."""

    async def clean(self, record: DataRecord) -> DataRecord:
        """Clean a single news article. Must be a NewsArticle instance."""
        if not isinstance(record, NewsArticle):
            raise TypeError(f"NewsCleaner expects NewsArticle, got {type(record).__name__}")

        # 1. Strip HTML from title and body
        record.title = self.strip_html(record.title)
        record.title = self.normalize_whitespace(record.title)
        record.body = self.strip_html(record.body)
        record.body = self.strip_control_chars(record.body)
        record.body = self.normalize_whitespace(record.body)
        record.body = self.truncate_text(record.body)

        # 2. Strip HTML from summary, generate if empty
        record.summary = self.strip_html(record.summary)
        record.summary = self.normalize_whitespace(record.summary)
        if not record.summary and record.body:
            record.summary = record.body[:300]

        # 3. Detect language
        if not record.language or record.body:
            lang = self.detect_language(record.title + " " + record.body[:500])
            from pipeline.models import Language
            record.language = Language(lang)

        # 4. Extract keywords
        text_for_kw = f"{record.title}\n{record.summary}\n{record.body[:1000]}"
        record.keywords = self.extract_keywords(text_for_kw)

        # 5. Compute content hash
        record.content_hash = record.compute_content_hash()

        return record

    async def clean_batch(self, records: list[DataRecord]) -> list[DataRecord]:
        """Clean a batch of records."""
        cleaned: list[DataRecord] = []
        for rec in records:
            try:
                cleaned.append(await self.clean(rec))
            except Exception as exc:
                logger.warning("Failed to clean news article %s: %s", getattr(rec, "title", "?"), exc)
        return cleaned
