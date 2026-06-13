"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def sample_news_article():
    """Return a sample NewsArticle for testing."""
    from datetime import datetime, timezone
    from pipeline.models import Language, NewsArticle, SourceType

    return NewsArticle(
        title="Copper price hits record high",
        url="https://www.mining.com/news/copper-record-high",
        source=SourceType.MINING_COM,
        published_date=datetime(2026, 6, 10, tzinfo=timezone.utc),
        body="Copper prices reached an all-time high today as supply concerns mounted.",
        summary="Copper prices reached an all-time high.",
        keywords=["copper", "price", "LME"],
        language=Language.EN,
    )


@pytest.fixture
def sample_policy_doc():
    """Return a sample PolicyDocument for testing."""
    from datetime import datetime, timezone
    from pipeline.models import Language, PolicyDocument, SourceType

    return PolicyDocument(
        title="Australia Critical Minerals Strategy Update",
        url="https://www.industry.gov.au/critical-minerals/strategy-update",
        source=SourceType.AU_DISR,
        published_date=datetime(2026, 6, 8, tzinfo=timezone.utc),
        body="The Australian government has released an updated critical minerals strategy.",
        summary="Updated critical minerals strategy released.",
        keywords=["critical minerals", "Australia", "strategy"],
        language=Language.EN,
    )


@pytest.fixture
def sample_price_record():
    """Return a sample PriceRecord for testing."""
    from datetime import date
    from pipeline.models import Commodity, PriceRecord, SourceType

    return PriceRecord(
        commodity=Commodity.COPPER,
        price=9850.0,
        currency="USD",
        unit="tonne",
        exchange=SourceType.LME,
        date=date(2026, 6, 12),
        source_url="https://www.lme.com/copper",
    )


@pytest.fixture
def sample_records(sample_news_article, sample_policy_doc, sample_price_record):
    """Return a list of all three record types."""
    return [sample_news_article, sample_policy_doc, sample_price_record]
