"""Cleaner for policy documents — boilerplate removal, Chinese text normalization."""

from __future__ import annotations

import logging
import re

from pipeline.cleaners.base import BaseCleaner
from pipeline.models import DataRecord, PolicyDocument

logger = logging.getLogger(__name__)


class PolicyCleaner(BaseCleaner):
    """Clean and validate PolicyDocument records."""

    async def clean(self, record: DataRecord) -> DataRecord:
        """Clean a single policy document. Must be a PolicyDocument instance."""
        if not isinstance(record, PolicyDocument):
            raise TypeError(f"PolicyCleaner expects PolicyDocument, got {type(record).__name__}")

        # 1. Strip HTML from title and body
        record.title = self.strip_html(record.title)
        record.title = self.normalize_whitespace(record.title)
        record.body = self.strip_html(record.body)
        record.body = self.strip_control_chars(record.body)
        record.body = self.normalize_whitespace(record.body)
        record.body = self.truncate_text(record.body)

        # 2. Remove common boilerplate
        record.body = self._remove_boilerplate(record.body)

        # 3. Generate summary if empty
        if not record.summary and record.body:
            record.summary = record.body[:300]

        # 4. Detect language
        lang = self.detect_language(record.title + " " + record.body[:500])
        from pipeline.models import Language
        record.language = Language(lang)

        # 5. Extract keywords
        text_for_kw = f"{record.title}\n{record.summary}\n{record.body[:1000]}"
        record.keywords = self.extract_keywords(text_for_kw)

        # 6. Compute content hash
        record.content_hash = record.compute_content_hash()

        return record

    async def clean_batch(self, records: list[DataRecord]) -> list[DataRecord]:
        """Clean a batch of records."""
        cleaned: list[DataRecord] = []
        for rec in records:
            try:
                cleaned.append(await self.clean(rec))
            except Exception as exc:
                logger.warning("Failed to clean policy doc %s: %s", getattr(rec, "title", "?"), exc)
        return cleaned

    @staticmethod
    def _remove_boilerplate(text: str) -> str:
        """Remove common government website boilerplate text."""
        # Chinese boilerplate patterns
        chinese_boilerplate = [
            r"版权所有[^\n]{0,50}中国稀土[^\n]{0,100}",
            r"地址[：:][^\n]{0,100}电话[：:][^\n]{0,50}",
            r"ICP[备证][^\n]{0,50}",
            r"技术支持[：:][^\n]{0,100}",
            r"网站地图\s*\|\s*联系我们\s*\|\s*法律声明",
        ]
        for pattern in chinese_boilerplate:
            text = re.sub(pattern, "", text)

        # English boilerplate
        english_boilerplate = [
            r"©\s*\d{4}\s+Commonwealth of Australia[^\n]{0,200}",
            r"Department of Industry, Science and Resources\s*\n\s*GPO Box[^\n]{0,200}",
            r"Disclaimer[^\n]{0,500}",
            r"Copyright\s+©\s+Commonwealth of Australia",
        ]
        for pattern in english_boilerplate:
            text = re.sub(pattern, "", text, flags=re.IGNORECASE)

        return text.strip()
