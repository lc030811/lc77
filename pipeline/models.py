"""Shared Pydantic models for all 3 data sources.

Schema design:
- NewsArticle:  mining.com / S&P Global RSS articles with full text
- PolicyDocument: policy pages from Chinese/Australian gov sites
- PriceRecord:   daily commodity prices from LME / SHFE / Shanghai Steel Union

Primary keys:
- NewsArticle + PolicyDocument: normalized URL (lowercase, trailing slash stripped)
- PriceRecord: composite key (commodity | date | exchange)
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, date
from enum import Enum
from typing import Union
from uuid import uuid4

from pydantic import BaseModel, Field, computed_field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class SourceType(str, Enum):
    MINING_COM = "mining_com"
    SP_GLOBAL = "sp_global"
    CRE_OL = "cre_ol"           # 中国稀土集团官网
    AU_DISR = "au_disf"         # Australia DISR Critical Minerals Strategy
    LME = "lme"
    SHFE = "shfe"
    SHANGHAI_STEEL = "mysteel"  # 上海钢联


class Commodity(str, Enum):
    COPPER = "copper"
    ZINC = "zinc"
    NICKEL = "nickel"
    LITHIUM = "lithium"
    IRON_ORE = "iron_ore"


class Language(str, Enum):
    EN = "en"
    ZH = "zh"


class SourceCategory(str, Enum):
    """High-level category for downstream filtering."""
    NEWS = "news"
    POLICY = "policy"
    PRICE = "price"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalize_url(url: str) -> str:
    """Normalize a URL for use as a primary key."""
    return url.strip().lower().rstrip("/")


def _compute_hash(*parts: str) -> str:
    """SHA-256 hex digest of concatenated parts."""
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def _strip_html(text: str) -> str:
    """Remove HTML tags from text."""
    return re.sub(r"<[^>]+>", " ", text).strip()


# ---------------------------------------------------------------------------
# Source 1: News Article
# ---------------------------------------------------------------------------

class NewsArticle(BaseModel):
    """An article from mining.com or S&P Global Mining RSS feeds."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    title: str
    url: str
    source: SourceType  # mining_com | sp_global
    published_date: datetime | None = None
    scraped_date: datetime = Field(default_factory=datetime.utcnow)
    body: str = ""
    summary: str = ""
    keywords: list[str] = Field(default_factory=list)
    language: Language = Language.EN
    content_hash: str = ""

    @computed_field
    @property
    def primary_key(self) -> str:
        return _normalize_url(self.url)

    @computed_field
    @property
    def category(self) -> SourceCategory:
        return SourceCategory.NEWS

    def compute_content_hash(self) -> str:
        """SHA-256 of title + first 500 chars of body."""
        body_segment = (self.body or "")[:500]
        return _compute_hash(self.title, body_segment)

    def text_for_embedding(self) -> str:
        """Text used for embedding."""
        parts = [self.title]
        if self.summary:
            parts.append(self.summary)
        elif self.body:
            parts.append(self.body[:1000])
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Source 2: Policy Document
# ---------------------------------------------------------------------------

class PolicyDocument(BaseModel):
    """A policy page from 中国稀土集团 or Australia DISR."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    title: str
    url: str
    source: SourceType  # cre_ol | au_disf
    published_date: datetime | None = None
    scraped_date: datetime = Field(default_factory=datetime.utcnow)
    body: str = ""
    summary: str = ""
    keywords: list[str] = Field(default_factory=list)
    language: Language = Language.ZH
    content_hash: str = ""

    @computed_field
    @property
    def primary_key(self) -> str:
        return _normalize_url(self.url)

    @computed_field
    @property
    def category(self) -> SourceCategory:
        return SourceCategory.POLICY

    def compute_content_hash(self) -> str:
        body_segment = (self.body or "")[:500]
        return _compute_hash(self.title, body_segment)

    def text_for_embedding(self) -> str:
        parts = [self.title]
        if self.summary:
            parts.append(self.summary)
        elif self.body:
            parts.append(self.body[:1000])
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Source 3: Price Record
# ---------------------------------------------------------------------------

class PriceRecord(BaseModel):
    """A daily commodity price from LME, SHFE, or Shanghai Steel Union."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    commodity: Commodity
    price: float
    currency: str = "USD"
    unit: str = "tonne"
    exchange: SourceType  # lme | shfe | mysteel
    date: date
    contract_month: str | None = None  # e.g. "2026-07"
    source_url: str = ""
    content_hash: str = ""

    @computed_field
    @property
    def primary_key(self) -> str:
        contract = self.contract_month or "spot"
        return f"{self.commodity.value}|{self.date.isoformat()}|{self.exchange.value}|{contract}"

    @computed_field
    @property
    def category(self) -> SourceCategory:
        return SourceCategory.PRICE

    def compute_content_hash(self) -> str:
        return _compute_hash(self.primary_key, str(self.price))

    def text_for_embedding(self) -> str:
        """Human-readable price description for embedding."""
        parts = [
            f"{self.commodity.value.upper()} price: {self.price} {self.currency}/{self.unit}",
            f"Exchange: {self.exchange.value.upper()}",
            f"Date: {self.date.isoformat()}",
        ]
        if self.contract_month:
            parts.append(f"Contract: {self.contract_month}")
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Union type
# ---------------------------------------------------------------------------

DataRecord = Union[NewsArticle, PolicyDocument, PriceRecord]
