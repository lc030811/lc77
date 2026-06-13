"""Request and response schemas for the /query endpoint."""

from __future__ import annotations

from datetime import date, datetime
from typing import Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Natural language query request.

    Example:
        {"query": "近 7 天澳洲锂出口政策有何变化?", "top_k": 5}
    """

    query: str = Field(
        ...,
        description="Natural language query in Chinese or English",
        min_length=1,
        max_length=2000,
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Number of results to return",
    )
    source_filter: list[str] | None = Field(
        default=None,
        description="Filter by source type: mining_com, sp_global, cre_ol, au_disf, lme, shfe, mysteel",
    )
    category_filter: list[str] | None = Field(
        default=None,
        description="Filter by category: news, policy, price",
    )
    date_from: date | None = Field(
        default=None,
        description="Only return results published on or after this date",
    )
    date_to: date | None = Field(
        default=None,
        description="Only return results published on or before this date",
    )


class SearchResult(BaseModel):
    """A single search result."""

    rank: int
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    title: str
    snippet: str = Field(..., description="First 300 chars of body with context")
    source: str
    source_type: str  # news | policy | price
    url: str
    published_date: str | None = None
    full_text: str


class QueryResponse(BaseModel):
    """Response to a /query request."""

    query: str
    results: list[SearchResult]
    total_found: int
    query_time_ms: float
    backend_info: str
