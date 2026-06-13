#!/usr/bin/env python3
"""Run the mining data aggregation pipeline.

Usage:
    python scripts/run_pipeline.py              # incremental (scrape + dedup)
    python scripts/run_pipeline.py --full       # full run
    python scripts/run_pipeline.py --demo       # demo mode (skip live scraping)
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.orchestration import PipelineOrchestrator


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description="Mining data pipeline runner")
    parser.add_argument(
        "--full", action="store_true",
        help="Full pipeline run (scrape all sources)",
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Use demo/fallback data instead of live scraping",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Verbose logging",
    )
    args = parser.parse_args()

    setup_logging(args.verbose)
    logger = logging.getLogger("run_pipeline")

    use_demo = args.demo or not args.full
    if args.demo:
        logger.info("Running in DEMO mode (will use generated data)")
    elif not args.full:
        logger.info("Running in incremental mode (will attempt live scraping with fallback)")

    orchestrator = PipelineOrchestrator()
    stats = await orchestrator.run_full_pipeline(use_demo=use_demo)

    print("\n" + "=" * 60)
    print("PIPELINE STATISTICS")
    print("=" * 60)
    for key, value in sorted(stats.items()):
        print(f"  {key:30s}: {value}")
    print("=" * 60)

    total = stats.get("total_in_store", 0)
    if total >= 600:
        logger.info("✓ Target met: %d records in store (≥600)", total)
    else:
        logger.warning("⚠ Below target: %d records in store (<600). Run again or use --full", total)


if __name__ == "__main__":
    asyncio.run(main())
