"""Retrieval service — embed query, search vector store, format results."""

from __future__ import annotations

import logging
import time
from datetime import date, datetime
from typing import Optional

from config import settings
from pipeline.embeddings import EmbeddingProvider
from pipeline.models import (
    DataRecord,
    NewsArticle,
    PolicyDocument,
    PriceRecord,
    SourceCategory,
)
from pipeline.vector_store import VectorStore
from serve.schemas import QueryRequest, QueryResponse, SearchResult

logger = logging.getLogger(__name__)


class RetrievalService:
    """Service that handles the full query → retrieval → formatting pipeline."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
    ) -> None:
        self._embed = embedding_provider
        self._store = vector_store

    async def query(self, q: QueryRequest) -> QueryResponse:
        """Execute a natural language query and return formatted results."""
        t0 = time.perf_counter()

        # Determine source filter from category_filter
        source_filter = q.source_filter
        if q.category_filter and not source_filter:
            source_filter = self._category_to_sources(q.category_filter)

        # Embed the query
        query_embedding = await self._embed.embed_query(q.query)

        # Search vector store
        raw_results = await self._store.search(
            query_embedding=query_embedding,
            top_k=q.top_k,
            source_filter=source_filter,
            date_from=q.date_from,
            date_to=q.date_to,
        )

        # Format results
        results: list[SearchResult] = []
        for rank, (record, score) in enumerate(raw_results, start=1):
            results.append(self._format_result(rank, record, score, q.query))

        query_time_ms = (time.perf_counter() - t0) * 1000

        backend = (
            f"{settings.VECTOR_STORE_BACKEND}+"
            f"{settings.LOCAL_MODEL_NAME.split('/')[-1]}"
        )

        return QueryResponse(
            query=q.query,
            results=results,
            total_found=len(results),
            query_time_ms=round(query_time_ms, 1),
            backend_info=backend,
        )

    # ------------------------------------------------------------------
    # Formatting
    # ------------------------------------------------------------------

    def _format_result(
        self, rank: int, record: DataRecord, score: float, query: str,
    ) -> SearchResult:
        """Format a single DataRecord into a SearchResult."""
        if isinstance(record, NewsArticle):
            return self._format_news(rank, record, score)
        elif isinstance(record, PolicyDocument):
            return self._format_policy(rank, record, score)
        elif isinstance(record, PriceRecord):
            return self._format_price(rank, record, score)
        else:
            # Fallback
            return SearchResult(
                rank=rank,
                relevance_score=round(score, 4),
                title="Unknown",
                snippet="",
                source="unknown",
                source_type="unknown",
                url="",
                full_text="",
            )

    def _format_news(self, rank: int, rec: NewsArticle, score: float) -> SearchResult:
        pub_date = rec.published_date.isoformat() if rec.published_date else None
        return SearchResult(
            rank=rank,
            relevance_score=round(score, 4),
            title=rec.title,
            snippet=rec.summary[:300] if rec.summary else rec.body[:300],
            source=str(rec.source.value),
            source_type=SourceCategory.NEWS.value,
            url=rec.url,
            published_date=pub_date,
            full_text=rec.body,
        )

    def _format_policy(self, rank: int, rec: PolicyDocument, score: float) -> SearchResult:
        pub_date = rec.published_date.isoformat() if rec.published_date else None
        return SearchResult(
            rank=rank,
            relevance_score=round(score, 4),
            title=rec.title,
            snippet=rec.summary[:300] if rec.summary else rec.body[:300],
            source=str(rec.source.value),
            source_type=SourceCategory.POLICY.value,
            url=rec.url,
            published_date=pub_date,
            full_text=rec.body,
        )

    def _format_price(self, rank: int, rec: PriceRecord, score: float) -> SearchResult:
        title = (
            f"{rec.commodity.value.upper()} — {rec.price} {rec.currency}/{rec.unit} "
            f"({rec.exchange.value.upper()})"
        )
        snippet = (
            f"{rec.commodity.value.upper()} price: {rec.price} {rec.currency} per {rec.unit} "
            f"on {rec.date.isoformat()}. Exchange: {rec.exchange.value.upper()}."
            + (f" Contract: {rec.contract_month}." if rec.contract_month else "")
        )
        return SearchResult(
            rank=rank,
            relevance_score=round(score, 4),
            title=title,
            snippet=snippet,
            source=str(rec.exchange.value),
            source_type=SourceCategory.PRICE.value,
            url=rec.source_url,
            published_date=rec.date.isoformat(),
            full_text=rec.text_for_embedding(),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _category_to_sources(categories: list[str]) -> list[str]:
        """Convert category_filter values to source_filter values."""
        source_map: dict[str, list[str]] = {
            "news": ["mining_com", "sp_global"],
            "policy": ["cre_ol", "au_disf"],
            "price": ["lme", "shfe", "mysteel"],
        }
        sources: list[str] = []
        for cat in categories:
            sources.extend(source_map.get(cat, []))
        return sources if sources else categories
