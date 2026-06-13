"""Deduplication engine — 3-pass strategy.

Pass 1: Exact match on primary key (normalized URL or composite key)
Pass 2: Exact match on content hash (SHA-256 of title + first 500 chars of body)
Pass 3: Fuzzy title match using token_set_ratio within ±N day window
"""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any

from rapidfuzz import fuzz

from config import settings
from pipeline.models import DataRecord, NewsArticle, PolicyDocument, PriceRecord

logger = logging.getLogger(__name__)


class DedupEngine:
    """Deduplicate DataRecords against a known set of existing keys and hashes."""

    def __init__(
        self,
        existing_keys: set[str] | None = None,
        existing_hashes: set[str] | None = None,
    ) -> None:
        self._keys: set[str] = existing_keys or set()
        self._hashes: set[str] = existing_hashes or set()
        self._fuzzy_threshold: float = settings.DEDUP_FUZZY_THRESHOLD
        self._day_window: int = settings.DEDUP_FUZZY_DAY_WINDOW

    # ------------------------------------------------------------------
    # Main dedup method
    # ------------------------------------------------------------------

    def deduplicate(
        self, records: list[DataRecord]
    ) -> tuple[list[DataRecord], int, int]:
        """Deduplicate a list of records.

        Returns:
            (new_records, exact_dup_count, near_dup_count)
        """
        if not records:
            return [], 0, 0

        # Pass 1: filter out exact primary-key duplicates
        after_pass1, exact_dups = self._dedup_by_key(records)

        # Pass 2: filter out exact content-hash duplicates
        after_pass2, hash_dups = self._dedup_by_hash(after_pass1)

        # Pass 3: fuzzy title match within time window
        after_pass3, fuzzy_dups = self._dedup_fuzzy(after_pass2)

        total_new = len(after_pass3)
        total_exact = exact_dups + hash_dups
        total_fuzzy = fuzzy_dups

        logger.info(
            "Dedup: %d new, %d exact dups, %d near-duplicates, from %d total",
            total_new, total_exact, total_fuzzy, len(records),
        )

        # Add new records' keys and hashes to our known sets
        for rec in after_pass3:
            self._keys.add(rec.primary_key)
            if rec.content_hash:
                self._hashes.add(rec.content_hash)

        return after_pass3, total_exact, total_fuzzy

    # ------------------------------------------------------------------
    # Pass 1: Primary key dedup
    # ------------------------------------------------------------------

    def _dedup_by_key(self, records: list[DataRecord]) -> tuple[list[DataRecord], int]:
        """Remove records whose primary_key is already known or appears earlier."""
        seen_in_batch: set[str] = set()
        keep: list[DataRecord] = []
        dups = 0

        for rec in records:
            key = rec.primary_key
            if key in self._keys or key in seen_in_batch:
                dups += 1
                continue
            seen_in_batch.add(key)
            keep.append(rec)

        return keep, dups

    # ------------------------------------------------------------------
    # Pass 2: Content hash dedup
    # ------------------------------------------------------------------

    def _dedup_by_hash(self, records: list[DataRecord]) -> tuple[list[DataRecord], int]:
        """Remove records whose content_hash matches an existing one."""
        seen_in_batch: set[str] = set()
        keep: list[DataRecord] = []
        dups = 0

        for rec in records:
            h = rec.content_hash
            if not h:
                keep.append(rec)
                continue
            if h in self._hashes or h in seen_in_batch:
                dups += 1
                continue
            seen_in_batch.add(h)
            keep.append(rec)

        return keep, dups

    # ------------------------------------------------------------------
    # Pass 3: Fuzzy title matching
    # ------------------------------------------------------------------

    def _dedup_fuzzy(self, records: list[DataRecord]) -> tuple[list[DataRecord], int]:
        """Detect near-duplicates by fuzzy-matching titles within a date window.

        Only applies to NewsArticle and PolicyDocument (PriceRecord has unique
        composite keys and structured text that doesn't benefit from fuzzy matching).
        Keeps the record with the longer body when a near-duplicate is found.
        """
        if not records:
            return [], 0

        # Only fuzzy-match news and policy records
        fuzzy_candidates = [
            (i, rec) for i, rec in enumerate(records)
            if isinstance(rec, (NewsArticle, PolicyDocument))
        ]
        if len(fuzzy_candidates) < 2:
            return records, 0

        dup_indices: set[int] = set()

        for a in range(len(fuzzy_candidates)):
            idx_i, rec_i = fuzzy_candidates[a]
            if idx_i in dup_indices:
                continue

            title_i = self._get_title(rec_i)
            date_i = self._get_date(rec_i)
            body_i = self._get_body_len(rec_i)

            for b in range(a + 1, len(fuzzy_candidates)):
                idx_j, rec_j = fuzzy_candidates[b]
                if idx_j in dup_indices:
                    continue

                title_j = self._get_title(rec_j)
                date_j = self._get_date(rec_j)

                # Skip if both are from different source categories
                if self._get_source_category(rec_i) != self._get_source_category(rec_j):
                    continue

                # Check date window
                if date_i and date_j:
                    delta = abs((date_i - date_j).days)
                    if delta > self._day_window:
                        continue

                # High threshold: only flag very close near-duplicates
                score = fuzz.token_sort_ratio(title_i, title_j) / 100.0
                if score >= 0.92:
                    body_j = self._get_body_len(rec_j)
                    if body_i >= body_j:
                        dup_indices.add(idx_j)
                    else:
                        dup_indices.add(idx_i)
                        break

        keep: list[DataRecord] = []
        for i, rec in enumerate(records):
            if i not in dup_indices:
                keep.append(rec)

        return keep, len(dup_indices)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_source_category(rec: DataRecord) -> str:
        if hasattr(rec, "source"):
            return str(rec.source).split(".")[-1]
        return "unknown"

    @staticmethod
    def _get_title(rec: DataRecord) -> str:
        if isinstance(rec, (NewsArticle, PolicyDocument)):
            return rec.title or ""
        if isinstance(rec, PriceRecord):
            return rec.text_for_embedding()[:200]
        return getattr(rec, "text_for_embedding", lambda: "")()[:200]

    @staticmethod
    def _get_date(rec: DataRecord) -> Any:
        """Get a date for comparison. Returns date or datetime or None."""
        for attr in ("published_date", "date", "scraped_date"):
            val = getattr(rec, attr, None)
            if val is not None:
                # If datetime, convert to date for comparison
                if hasattr(val, "date"):
                    return val.date() if hasattr(val, "date") else val
                return val
        return None

    @staticmethod
    def _get_body_len(rec: DataRecord) -> int:
        """Get body length for tie-breaking."""
        if hasattr(rec, "body"):
            return len(getattr(rec, "body", "") or "")
        return 0
