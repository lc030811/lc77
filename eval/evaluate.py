"""Evaluation runner — iterates ground truth Q&As, computes recall@5 + faithfulness."""

from __future__ import annotations

import logging
import time
from typing import Any

from eval.ground_truth import GROUND_TRUTH, GroundTruthItem
from eval.metrics import faithfulness_score, recall_at_k
from pipeline.embeddings import EmbeddingProvider, get_embedding_provider
from pipeline.vector_store import VectorStore, get_vector_store
from serve.schemas import QueryRequest

logger = logging.getLogger(__name__)


async def run_evaluation(query_id: str | None = None) -> dict[str, Any]:
    """Run evaluation on all (or a specific) ground truth queries.

    Args:
        query_id: If provided, evaluate only this query ID.

    Returns:
        Dict with summary stats and per-query details.
    """
    # Initialize services
    embedding_provider = get_embedding_provider()
    vector_store = get_vector_store()

    count = await vector_store.count()
    if count == 0:
        logger.error("Vector store is empty! Run the pipeline first with: python scripts/run_pipeline.py --demo")
        return {
            "num_queries": 0,
            "mean_recall_at_5": 0.0,
            "mean_faithfulness": 0.0,
            "mean_query_time_ms": 0.0,
            "details": [],
            "error": "Vector store is empty",
        }

    # Select queries to evaluate
    if query_id:
        items = [item for item in GROUND_TRUTH if item["id"] == query_id]
        if not items:
            logger.error("Query ID '%s' not found in ground truth", query_id)
            return {"error": f"Query ID '{query_id}' not found"}
    else:
        items = list(GROUND_TRUTH)

    logger.info("Running evaluation on %d queries (store has %d records)", len(items), count)

    details: list[dict[str, Any]] = []
    recall_scores: list[float] = []
    faith_scores: list[float] = []
    query_times: list[float] = []

    for item in items:
        logger.info("Evaluating %s: %s", item["id"], item["query"][:80])

        t0 = time.perf_counter()

        # Build query request
        req = QueryRequest(
            query=item["query"],
            top_k=5,
        )

        # Embed + search manually (avoid HTTP overhead)
        query_embedding = await embedding_provider.embed_query(req.query)
        raw_results = await vector_store.search(
            query_embedding=query_embedding,
            top_k=req.top_k,
        )

        query_time_ms = (time.perf_counter() - t0) * 1000
        query_times.append(query_time_ms)

        # Collect retrieved URLs
        retrieved_urls: list[str] = []
        retrieved_contexts: list[str] = []
        for rec, _score in raw_results:
            url = getattr(rec, "url", "") or getattr(rec, "source_url", "")
            if url:
                retrieved_urls.append(url)
            text = getattr(rec, "text_for_embedding", lambda: "")()
            retrieved_contexts.append(text)

        # Compute recall@5
        rec = recall_at_k(retrieved_urls, item["relevant_urls"], k=5)
        recall_scores.append(rec)

        # Compute faithfulness
        faith = await faithfulness_score(
            query=item["query"],
            retrieved_contexts=retrieved_contexts,
            golden_answer=item["golden_answer"],
        )
        faith_scores.append(faith)

        details.append({
            "id": item["id"],
            "query": item["query"][:100],
            "recall_at_5": round(rec, 4),
            "faithfulness": round(faith, 2),
            "query_time_ms": round(query_time_ms, 1),
            "retrieved_urls": retrieved_urls,
        })

        logger.info(
            "  %s: recall@5=%.2f, faithfulness=%.1f, time=%.0fms",
            item["id"], rec, faith, query_time_ms,
        )

    # Aggregate
    mean_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
    mean_faith = sum(faith_scores) / len(faith_scores) if faith_scores else 0.0
    mean_time = sum(query_times) / len(query_times) if query_times else 0.0

    return {
        "num_queries": len(items),
        "mean_recall_at_5": round(mean_recall, 4),
        "mean_faithfulness": round(mean_faith, 2),
        "mean_query_time_ms": round(mean_time, 1),
        "details": details,
    }
