"""FastAPI application with lifespan events for model loading."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import settings
from pipeline.embeddings import get_embedding_provider
from pipeline.vector_store import get_vector_store
from serve.retriever import RetrievalService
from serve.routes import router

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models and vector store on startup, clean up on shutdown."""
    logger.info("=" * 50)
    logger.info("Starting Mining Data Query Service")
    logger.info("=" * 50)

    # Initialize embedding provider and vector store
    try:
        embedding_provider = get_embedding_provider()
        vector_store = get_vector_store()
        app.state.retrieval_service = RetrievalService(
            embedding_provider=embedding_provider,
            vector_store=vector_store,
        )

        count = await vector_store.count()
        logger.info("Backend: %s + %s", settings.VECTOR_STORE_BACKEND, settings.EMBEDDING_BACKEND)
        logger.info("Vector store: %d records", count)
        logger.info("Ready to accept queries at POST /query")
    except Exception as exc:
        logger.error("Failed to initialize retrieval service: %s", exc)
        app.state.retrieval_service = None

    yield

    logger.info("Shutting down Mining Data Query Service")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Mining Data Aggregation Pipeline",
        description=(
            "自然语言查询接口 — 矿业新闻 + 关键矿产政策 + 商品价格 "
            "三源聚合管线。Supports Chinese and English queries."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    # CORS — allow all origins for development
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)

    return app


app = create_app()
