"""API routes for the mining data query service."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request

from serve.retriever import RetrievalService
from serve.schemas import QueryRequest, QueryResponse

logger = logging.getLogger(__name__)

router = APIRouter()


def get_retrieval_service(request: Request) -> RetrievalService:
    """Get the RetrievalService from app state."""
    svc = request.app.state.retrieval_service
    if svc is None:
        raise HTTPException(
            status_code=503,
            detail="Retrieval service is not initialized. Run the pipeline first.",
        )
    return svc


@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest, req: Request) -> QueryResponse:
    """Natural language query over mining news, policy, and price data.

    Accepts queries in Chinese or English. Returns top-k relevant results
    with relevance scores, snippets, and full text.

    Example queries:
      - "近 7 天澳洲锂出口政策有何变化?"
      - "What is the LME copper price trend?"
      - "稀土开采最新政策是什么?"
      - "iron ore price forecast 2026"
    """
    svc = get_retrieval_service(req)
    try:
        return await svc.query(request)
    except Exception as exc:
        logger.error("Query failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Query failed: {exc}")


@router.get("/health")
async def health(request: Request) -> dict:
    """Health check endpoint — returns store status and record count."""
    svc = request.app.state.retrieval_service
    if svc is None:
        return {"status": "not_initialized", "records": 0}
    try:
        count = await svc._store.count()
        return {"status": "ok", "records": count}
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}
