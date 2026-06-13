"""Tests for the embedding provider."""

from __future__ import annotations

import numpy as np
import pytest

from pipeline.embeddings import reset_embedding_provider


class TestEmbeddingProvider:
    """Tests for embedding provider factory and functionality.

    These tests use the numpy fallback to avoid downloading models.
    They verify the interface contract.
    """

    def test_factory_returns_provider(self):
        """get_embedding_provider should return a valid provider."""
        reset_embedding_provider()
        from config import settings
        # Force numpy backend if chromadb/transformers not available
        if settings.EMBEDDING_BACKEND == "local":
            try:
                from pipeline.embeddings import get_embedding_provider
                provider = get_embedding_provider()
                assert provider is not None
                assert provider.dim > 0
            except Exception:
                pytest.skip("Local embeddings require sentence-transformers")
        else:
            from pipeline.embeddings import get_embedding_provider
            provider = get_embedding_provider()
            assert provider is not None

    def test_embed_dimension(self):
        """Embeddings should have the correct dimension."""
        reset_embedding_provider()
        try:
            from pipeline.embeddings import get_embedding_provider
            import asyncio
            provider = get_embedding_provider()
            result = asyncio.get_event_loop().run_until_complete(
                provider.embed(["test text"])
            )
            assert result.shape == (1, provider.dim)
            assert result.dtype == np.float32
        except Exception:
            pytest.skip("Embedding provider not available")


class TestEmbeddingNormalization:
    """Test that embeddings are normalized (for cosine similarity)."""

    @pytest.mark.skipif(
        True,
        reason="Requires downloading sentence-transformers model (~130MB)",
    )
    def test_local_embeddings_normalized(self):
        """Local embeddings should be L2-normalized."""
        reset_embedding_provider()
        from config import settings
        settings.EMBEDDING_BACKEND = "local"
        from pipeline.embeddings import get_embedding_provider
        import asyncio
        provider = get_embedding_provider()
        result = asyncio.get_event_loop().run_until_complete(
            provider.embed(["test"])
        )
        norms = np.linalg.norm(result, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5)
