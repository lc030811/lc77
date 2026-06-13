"""Abstract base cleaner with common text normalization utilities."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any

from pipeline.models import DataRecord


class BaseCleaner(ABC):
    """Abstract base for data cleaners.

    Subclasses must implement:
      - async clean(record) -> DataRecord
    """

    # ------------------------------------------------------------------
    # Text normalization
    # ------------------------------------------------------------------

    @staticmethod
    def normalize_whitespace(text: str) -> str:
        """Collapse multiple whitespace chars into single spaces."""
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def strip_html(text: str) -> str:
        """Remove HTML tags."""
        return re.sub(r"<[^>]+>", " ", text).strip()

    @staticmethod
    def strip_control_chars(text: str) -> str:
        """Remove control characters except newlines and tabs."""
        return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)

    @staticmethod
    def truncate_text(text: str, max_chars: int = 10000) -> str:
        """Truncate text to max_chars, trying to break at a sentence boundary."""
        if len(text) <= max_chars:
            return text
        truncated = text[:max_chars]
        # Try to break at last period, question mark, or newline
        for sep in ["\n", ". ", "? ", "! "]:
            last = truncated.rfind(sep)
            if last > max_chars * 0.7:
                return truncated[:last + len(sep)]
        return truncated

    @staticmethod
    def extract_keywords(text: str, min_length: int = 3, max_keywords: int = 10) -> list[str]:
        """Simple keyword extraction based on capitalization and frequency.

        For production, replace with keybert / jieba + TF-IDF.
        Extracts:
        - ALL-CAPS words (acronyms)
        - Capitalized phrases (proper nouns)
        - Common mining/commodity terms
        """
        COMMON_MINING_TERMS: set[str] = {
            # English
            "copper", "zinc", "nickel", "lithium", "iron ore", "iron", "ore",
            "mining", "mine", "mineral", "critical mineral", "rare earth",
            "commodity", "commodities", "LME", "SHFE", "price", "supply",
            "demand", "production", "export", "import", "policy", "strategy",
            "smelter", "refinery", "processing", "concentrate", "cathode",
            "battery", "EV", "electric vehicle", "energy transition",
            "ESG", "sustainability", "decarbonization", "net zero",
            "BHP", "Rio Tinto", "Vale", "Glencore", "Freeport",
            # Chinese
            "稀土", "锂", "铜", "锌", "镍", "铁矿石", "开采", "矿山",
            "冶炼", "加工", "出口", "进口", "供应链", "新能源",
            "电池", "电动车", "碳中和", "绿色矿山",
        }

        text_lower = text.lower()
        keywords: set[str] = set()

        # Check for known mining terms
        for term in COMMON_MINING_TERMS:
            if term.lower() in text_lower:
                keywords.add(term)

        # Extract ALL-CAPS words (acronyms like LME, SHFE, ESG)
        caps = re.findall(r"\b[A-Z]{2,6}\b", text)
        for c in caps:
            if len(c) >= 2:
                keywords.add(c)

        # Extract Capitalized Phrases (2-3 words)
        proper = re.findall(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\b", text)
        for p in proper:
            if len(p) > min_length:
                keywords.add(p)

        return sorted(keywords)[:max_keywords]

    @staticmethod
    def detect_language(text: str) -> str:
        """Simple language detection. Returns 'zh' or 'en'.

        Checks for Chinese character ranges.
        """
        chinese_chars = len(re.findall(r"[一-鿿]", text))
        if chinese_chars > 5:
            return "zh"
        return "en"

    # ------------------------------------------------------------------
    # Abstract
    # ------------------------------------------------------------------

    @abstractmethod
    async def clean(self, record: DataRecord) -> DataRecord:
        """Clean and validate a single record. Returns the cleaned record."""
        ...
