"""Tests for the deduplication engine."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from pipeline.dedup import DedupEngine
from pipeline.models import Language, NewsArticle, SourceType


def _make_article(title: str, url: str, body: str, days_ago: int = 0) -> NewsArticle:
    from datetime import timedelta

    article = NewsArticle(
        title=title,
        url=url,
        source=SourceType.MINING_COM,
        published_date=datetime.now(timezone.utc) - timedelta(days=days_ago),
        body=body,
        language=Language.EN,
    )
    # Compute content hash
    article.content_hash = article.compute_content_hash()
    return article


class TestDedupEngine:
    """Tests for the 3-pass deduplication engine."""

    def test_pass1_exact_url_match(self):
        """Records with the same normalized URL should be deduplicated."""
        engine = DedupEngine()
        records = [
            _make_article("Article A", "https://mining.com/news/123", "Body A"),
            _make_article("Article A Copy", "https://mining.com/news/123", "Different body"),
        ]
        new, exact, fuzzy = engine.deduplicate(records)
        assert len(new) == 1
        assert exact == 1  # second record's URL matched first
        assert fuzzy == 0

    def test_pass1_url_normalization(self):
        """URL normalization should catch trailing slash variants."""
        engine = DedupEngine()
        records = [
            _make_article("Article A", "https://MINING.COM/news/123/", "Body A"),
            _make_article("Article A", "https://mining.com/news/123", "Body A"),
        ]
        new, exact, fuzzy = engine.deduplicate(records)
        assert len(new) == 1

    def test_pass2_content_hash_match(self):
        """Records with the same content hash should be deduplicated."""
        engine = DedupEngine()
        records = [
            _make_article("Same Title", "https://mining.com/news/a", "Same body content here"),
            _make_article("Same Title", "https://mining.com/news/b", "Same body content here"),
        ]
        new, exact, fuzzy = engine.deduplicate(records)
        assert len(new) == 1
        # First record goes through pass1 (new URL), second hits pass2 (same hash)
        assert exact + fuzzy >= 1

    def test_pass3_fuzzy_title_match(self):
        """Similar titles within date window should be flagged as near-duplicates."""
        engine = DedupEngine()
        records = [
            _make_article(
                "Copper price surges to record high on supply fears",
                "https://mining.com/news/copper-1",
                "Longer body with more details about the copper price surge...",
                days_ago=0,
            ),
            _make_article(
                "Copper prices surge to record highs on supply fear",
                "https://mining.com/news/copper-2",
                "Short body.",
                days_ago=1,
            ),
        ]
        new, exact, fuzzy = engine.deduplicate(records)
        assert len(new) == 1  # near-duplicate, keep the one with longer body
        assert fuzzy == 1
        # The longer body should be kept
        assert "Longer body" in new[0].body

    def test_no_dedup_different_titles(self):
        """Different titles should not be deduplicated."""
        engine = DedupEngine()
        records = [
            _make_article("Zinc market outlook 2026", "https://mining.com/news/zinc", "Zinc body"),
            _make_article("Nickel supply from Indonesia grows", "https://mining.com/news/nickel", "Nickel body"),
        ]
        new, exact, fuzzy = engine.deduplicate(records)
        assert len(new) == 2
        assert exact == 0
        assert fuzzy == 0

    def test_existing_keys_prevent_insertion(self):
        """Records whose primary keys are already in existing_keys should be dropped."""
        engine = DedupEngine(
            existing_keys={"https://mining.com/news/existing"},
        )
        records = [
            _make_article("Existing Article", "https://mining.com/news/existing", "Body"),
            _make_article("New Article", "https://mining.com/news/new", "New body"),
        ]
        new, exact, fuzzy = engine.deduplicate(records)
        assert len(new) == 1
        assert new[0].title == "New Article"

    def test_empty_records(self):
        """Empty list should return empty results."""
        engine = DedupEngine()
        new, exact, fuzzy = engine.deduplicate([])
        assert new == []
        assert exact == 0
        assert fuzzy == 0

    def test_keeps_longer_body_on_fuzzy_match(self):
        """When fuzzy-matching finds near-duplicates, keep the record with longer body."""
        engine = DedupEngine()
        records = [
            _make_article(
                "Lithium market analysis and outlook for 2026",
                "https://mining.com/news/lithium-1",
                "Short summary.",
                days_ago=0,
            ),
            _make_article(
                "Lithium market analysis and outlook 2026",
                "https://mining.com/news/lithium-2",
                "A very detailed and comprehensive analysis of the lithium market with multiple paragraphs.",
                days_ago=0,
            ),
        ]
        new, exact, fuzzy = engine.deduplicate(records)
        assert len(new) == 1
        assert "comprehensive analysis" in new[0].body
