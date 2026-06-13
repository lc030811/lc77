"""Cleaner for price records — validate ranges, normalize units, compute hash."""

from __future__ import annotations

import logging
from datetime import date

from pipeline.cleaners.base import BaseCleaner
from pipeline.models import Commodity, DataRecord, PriceRecord

logger = logging.getLogger(__name__)

# Plausible price ranges for validation
PRICE_RANGES: dict[Commodity, tuple[float, float]] = {
    Commodity.COPPER: (5000, 15000),       # USD/tonne
    Commodity.ZINC: (1500, 5000),          # USD/tonne
    Commodity.NICKEL: (10000, 30000),      # USD/tonne
    Commodity.LITHIUM: (50000, 600000),    # CNY/tonne
    Commodity.IRON_ORE: (400, 1200),       # CNY/tonne (62% Fe wet basis)
}


class PriceCleaner(BaseCleaner):
    """Clean and validate PriceRecord records."""

    async def clean(self, record: DataRecord) -> DataRecord:
        """Clean a single price record. Must be a PriceRecord instance."""
        if not isinstance(record, PriceRecord):
            raise TypeError(f"PriceCleaner expects PriceRecord, got {type(record).__name__}")

        # 1. Validate price range
        low, high = PRICE_RANGES.get(record.commodity, (0, float("inf")))
        if not (low <= record.price <= high):
            logger.warning(
                "Price %s for %s is outside plausible range [%s, %s]",
                record.price, record.commodity, low, high,
            )

        # 2. Normalize unit
        record.unit = record.unit.lower().strip()

        # 3. Validate date is not in the future
        if record.date > date.today():
            logger.warning("Price date %s is in the future, clamping to today", record.date)
            record.date = date.today()

        # 4. Compute content hash
        record.content_hash = record.compute_content_hash()

        return record

    async def clean_batch(self, records: list[DataRecord]) -> list[DataRecord]:
        """Clean a batch of records."""
        cleaned: list[DataRecord] = []
        for rec in records:
            try:
                cleaned.append(await self.clean(rec))
            except Exception as exc:
                logger.warning(
                    "Failed to clean price record %s/%s: %s",
                    getattr(rec, "commodity", "?"), getattr(rec, "date", "?"), exc,
                )
        return cleaned
