"""Pipeline orchestrator — wires scrapers → cleaners → dedup → embed → store.

Usage:
    orchestrator = PipelineOrchestrator()
    stats = await orchestrator.run_full_pipeline()
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from config import settings
from pipeline.cleaners.news_cleaner import NewsCleaner
from pipeline.cleaners.policy_cleaner import PolicyCleaner
from pipeline.cleaners.price_cleaner import PriceCleaner
from pipeline.dedup import DedupEngine
from pipeline.embeddings import EmbeddingProvider, get_embedding_provider
from pipeline.models import (
    DataRecord,
    NewsArticle,
    PolicyDocument,
    PriceRecord,
    SourceCategory,
)
from pipeline.scrapers.mining_news import MiningNewsScraper
from pipeline.scrapers.policy import PolicyScraper
from pipeline.scrapers.prices import PriceScraper
from pipeline.vector_store import VectorStore, get_vector_store

logger = logging.getLogger(__name__)


class PipelineOrchestrator:
    """Orchestrate the full ETL pipeline: collect → clean → dedup → embed → store."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store

    @property
    def embedding_provider(self) -> EmbeddingProvider:
        if self._embedding_provider is None:
            self._embedding_provider = get_embedding_provider()
        return self._embedding_provider

    @property
    def vector_store(self) -> VectorStore:
        if self._vector_store is None:
            self._vector_store = get_vector_store()
        return self._vector_store

    # ------------------------------------------------------------------
    # Full pipeline
    # ------------------------------------------------------------------

    async def run_full_pipeline(self, use_demo: bool = False) -> dict[str, Any]:
        """Run the complete pipeline and return statistics."""
        stats: dict[str, Any] = {}
        t0 = time.perf_counter()

        # ------------------------------------------------------------------
        # Phase 1: Collect
        # ------------------------------------------------------------------
        logger.info("=" * 60)
        logger.info("PHASE 1: Collect")
        logger.info("=" * 60)

        news_scraper = MiningNewsScraper(use_demo=use_demo)
        policy_scraper = PolicyScraper(use_demo=use_demo)
        price_scraper = PriceScraper(use_demo=use_demo)

        raw_news, raw_policy, raw_prices = await asyncio.gather(
            news_scraper.run(),
            policy_scraper.run(),
            price_scraper.run(),
        )

        await asyncio.gather(
            news_scraper.close(),
            policy_scraper.close(),
            price_scraper.close(),
        )

        stats["raw_news"] = len(raw_news)
        stats["raw_policy"] = len(raw_policy)
        stats["raw_prices"] = len(raw_prices)
        stats["raw_total"] = len(raw_news) + len(raw_policy) + len(raw_prices)
        logger.info(
            "Collected: %d news + %d policy + %d prices = %d total",
            len(raw_news), len(raw_policy), len(raw_prices), stats["raw_total"],
        )

        # ------------------------------------------------------------------
        # Phase 2: Clean
        # ------------------------------------------------------------------
        logger.info("=" * 60)
        logger.info("PHASE 2: Clean")
        logger.info("=" * 60)

        news_cleaner = NewsCleaner()
        policy_cleaner = PolicyCleaner()
        price_cleaner = PriceCleaner()

        cleaned_news = await news_cleaner.clean_batch(list(raw_news))
        cleaned_policy = await policy_cleaner.clean_batch(list(raw_policy))
        cleaned_prices = await price_cleaner.clean_batch(list(raw_prices))

        stats["cleaned_news"] = len(cleaned_news)
        stats["cleaned_policy"] = len(cleaned_policy)
        stats["cleaned_prices"] = len(cleaned_prices)
        stats["cleaned_total"] = len(cleaned_news) + len(cleaned_policy) + len(cleaned_prices)

        # Save cleaned data
        self._save_cleaned(cleaned_news, "news")
        self._save_cleaned(cleaned_policy, "policy")
        self._save_cleaned(cleaned_prices, "prices")
        logger.info("Cleaned: %d total records", stats["cleaned_total"])

        # ------------------------------------------------------------------
        # Phase 3: Dedup
        # ------------------------------------------------------------------
        logger.info("=" * 60)
        logger.info("PHASE 3: Dedup")
        logger.info("=" * 60)

        existing_keys = await self.vector_store.get_existing_keys()
        existing_hashes = await self.vector_store.get_existing_hashes()

        logger.info(
            "Existing in store: %d keys, %d hashes",
            len(existing_keys), len(existing_hashes),
        )

        dedup_engine = DedupEngine(
            existing_keys=existing_keys,
            existing_hashes=existing_hashes,
        )

        all_cleaned = cleaned_news + cleaned_policy + cleaned_prices
        new_records, exact_dups, fuzzy_dups = dedup_engine.deduplicate(all_cleaned)

        stats["new_after_dedup"] = len(new_records)
        stats["exact_duplicates"] = exact_dups
        stats["fuzzy_duplicates"] = fuzzy_dups
        logger.info(
            "Dedup result: %d new, %d exact dups, %d fuzzy dups",
            len(new_records), exact_dups, fuzzy_dups,
        )

        # ------------------------------------------------------------------
        # Phase 4: Embed
        # ------------------------------------------------------------------
        logger.info("=" * 60)
        logger.info("PHASE 4: Embed")
        logger.info("=" * 60)

        if new_records:
            texts = [rec.text_for_embedding() for rec in new_records]
            t_embed_start = time.perf_counter()
            embeddings = await self.embedding_provider.embed(texts)
            t_embed = time.perf_counter() - t_embed_start
            stats["embed_time_sec"] = round(t_embed, 2)
            stats["embed_count"] = len(new_records)
            logger.info(
                "Embedded %d texts in %.1fs (%.0f texts/s)",
                len(new_records), t_embed, len(new_records) / max(t_embed, 0.001),
            )
        else:
            embeddings = np.empty((0, self.embedding_provider.dim), dtype=np.float32)
            stats["embed_time_sec"] = 0
            stats["embed_count"] = 0
            logger.info("No new records to embed")

        # ------------------------------------------------------------------
        # Phase 5: Store
        # ------------------------------------------------------------------
        logger.info("=" * 60)
        logger.info("PHASE 5: Store")
        logger.info("=" * 60)

        if new_records:
            added = await self.vector_store.add(new_records, embeddings)
            stats["stored"] = added
        else:
            stats["stored"] = 0

        total_in_store = await self.vector_store.count()
        stats["total_in_store"] = total_in_store

        # ------------------------------------------------------------------
        # Summary
        # ------------------------------------------------------------------
        stats["total_time_sec"] = round(time.perf_counter() - t0, 2)
        logger.info("=" * 60)
        logger.info("PIPELINE COMPLETE")
        logger.info("=" * 60)
        logger.info(
            "Raw: %d → Cleaned: %d → New: %d → Stored: %d → Total in DB: %d",
            stats["raw_total"], stats["cleaned_total"],
            stats["new_after_dedup"], stats["stored"], stats["total_in_store"],
        )
        logger.info("Total time: %.1fs", stats["total_time_sec"])

        return stats

    # ------------------------------------------------------------------
    # Incremental run
    # ------------------------------------------------------------------

    async def run_incremental(self) -> dict[str, Any]:
        """Run pipeline in incremental mode (scrapes, then dedup against existing)."""
        return await self.run_full_pipeline(use_demo=False)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _save_cleaned(self, records: list[DataRecord], category: str) -> None:
        """Save cleaned records as JSONL."""
        out_dir = settings.CLEANED_DIR / category
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        filepath = out_dir / f"{ts}.jsonl"
        with open(filepath, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(rec.model_dump_json() + "\n")
        logger.info("Saved %d cleaned %s records to %s", len(records), category, filepath)
