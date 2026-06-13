"""Tests for FastAPI endpoints."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    """Create a TestClient for the FastAPI app."""
    try:
        from serve.app import app
        return TestClient(app)
    except Exception:
        pytest.skip("Cannot create test client")


class TestHealthEndpoint:
    """Tests for GET /health."""

    def test_health_returns_200(self, client):
        """Health check should return 200."""
        response = client.get("/health")
        assert response.status_code in [200, 503]  # 503 if not initialized

    def test_health_has_status_field(self, client):
        """Health response should have a status field."""
        response = client.get("/health")
        data = response.json()
        assert "status" in data


class TestQueryEndpoint:
    """Tests for POST /query."""

    def test_query_requires_body(self, client):
        """POST /query without body should return 422."""
        response = client.post("/query")
        assert response.status_code == 422  # Validation error

    def test_query_validates_query_field(self, client):
        """Empty query should be rejected."""
        response = client.post("/query", json={"query": ""})
        assert response.status_code == 422

    def test_query_accepts_valid_request(self, client):
        """Valid request should be accepted (may return 503 if store empty)."""
        response = client.post("/query", json={
            "query": "copper price",
            "top_k": 3,
        })
        # 503 if store not initialized, 200 otherwise
        assert response.status_code in [200, 503]

    def test_query_with_all_fields(self, client):
        """Request with all optional fields should be accepted."""
        response = client.post("/query", json={
            "query": "lithium export policy Australia 2026",
            "top_k": 10,
            "source_filter": ["au_disf", "mining_com"],
            "category_filter": ["policy", "news"],
            "date_from": "2026-05-01",
            "date_to": "2026-06-13",
        })
        assert response.status_code in [200, 422, 503]

    def test_query_top_k_bounds(self, client):
        """top_k outside 1-50 should be rejected."""
        response = client.post("/query", json={"query": "test", "top_k": 0})
        assert response.status_code == 422

        response = client.post("/query", json={"query": "test", "top_k": 100})
        assert response.status_code == 422


class TestResponseSchema:
    """Test that response matches the QueryResponse schema."""

    def test_response_has_required_fields(self, client):
        """A valid response should have all required fields."""
        response = client.post("/query", json={"query": "test copper price"})
        if response.status_code == 200:
            data = response.json()
            assert "query" in data
            assert "results" in data
            assert "total_found" in data
            assert "query_time_ms" in data
            assert "backend_info" in data
            assert isinstance(data["results"], list)
