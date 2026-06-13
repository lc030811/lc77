#!/usr/bin/env python3
"""Run evaluation on the mining data pipeline.

Usage:
    python scripts/run_eval.py                  # run all 20 eval queries
    python scripts/run_eval.py --query-id gt_001 # run single query
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.evaluate import run_evaluation


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description="Mining pipeline evaluation runner")
    parser.add_argument(
        "--query-id", type=str, default=None,
        help="Run evaluation for a specific query ID (e.g., gt_001)",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Verbose logging",
    )
    args = parser.parse_args()

    setup_logging(args.verbose)
    logger = logging.getLogger("run_eval")

    results = await run_evaluation(query_id=args.query_id)

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Queries evaluated:        {results['num_queries']}")
    print(f"  Mean Recall@5:            {results['mean_recall_at_5']:.3f}")
    print(f"  Mean Faithfulness:        {results['mean_faithfulness']:.3f}")
    print(f"  Mean Query Time (ms):     {results['mean_query_time_ms']:.1f}")
    print("=" * 60)

    # Per-query breakdown
    if results.get("details"):
        print("\nPer-query breakdown:")
        for detail in results["details"]:
            print(
                f"  {detail['id']}: recall@5={detail['recall_at_5']:.2f}, "
                f"faithfulness={detail.get('faithfulness', 'N/A')}, "
                f"time={detail['query_time_ms']:.0f}ms"
            )


if __name__ == "__main__":
    asyncio.run(main())
