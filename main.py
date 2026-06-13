"""Entry point for the Mining Data Aggregation Pipeline API.

Run with:
    uvicorn main:app --reload

Or:
    python -m uvicorn main:app --reload
"""

from serve.app import app

__all__ = ["app"]
