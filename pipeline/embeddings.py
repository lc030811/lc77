"""Embedding provider abstraction — local (bge-small-zh) + OpenAI fallback.

Configuration via settings:
  EMBEDDING_BACKEND=local   → sentence-transformers (BAAI/bge-small-zh-v1.5)
  EMBEDDING_BACKEND=openai  → OpenAI text-embedding-3-small
"""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod

import numpy as np

from config import settings

logger = logging.getLogger(__name__)


class EmbeddingProvider(ABC):
    """Abstract embedding provider."""

    @property
    @abstractmethod
    def dim(self) -> int:
        """Embedding dimension."""
        ...

    @abstractmethod
    async def embed(self, texts: list[str]) -> np.ndarray:
        """Embed a list of texts. Returns (n, dim) array."""
        ...

    async def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string. Returns (dim,) array."""
        result = await self.embed([query])
        return result[0]

    @abstractmethod
    def health_check(self) -> bool:
        """Check if the provider is operational."""
        ...


# ---------------------------------------------------------------------------
# Local: sentence-transformers with BAAI/bge-small-zh-v1.5
# ---------------------------------------------------------------------------

class LocalEmbeddingProvider(EmbeddingProvider):
    """Sentence-transformers with BAAI/bge-small-zh-v1.5 (384-dim).

    The BGE model uses an instruction prefix for queries:
      "Represent this sentence for searching relevant passages: "
    """

    QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

    def __init__(self) -> None:
        self._model = None
        self._model_name = settings.LOCAL_MODEL_NAME
        self._batch_size = settings.EMBEDDING_BATCH_SIZE

    @property
    def dim(self) -> int:
        return 384  # bge-small-zh-v1.5

    def _load_model(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading embedding model: %s", self._model_name)
            self._model = SentenceTransformer(self._model_name)
            logger.info("Embedding model loaded (dim=%d)", self.dim)
        except ImportError:
            raise ImportError(
                "sentence-transformers not installed. "
                "Install with: pip install sentence-transformers"
            )
        except Exception as exc:
            logger.error("Failed to load model '%s': %s", self._model_name, exc)
            raise

    async def embed(self, texts: list[str]) -> np.ndarray:
        """Embed texts using local model."""
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)

        self._load_model()
        assert self._model is not None

        # Run in thread to avoid blocking
        loop = asyncio.get_running_loop()
        embeddings = await loop.run_in_executor(
            None,
            lambda: self._model.encode(
                texts,
                batch_size=self._batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
            ),
        )
        return np.asarray(embeddings, dtype=np.float32)

    async def embed_query(self, query: str) -> np.ndarray:
        """Embed query with BGE instruction prefix."""
        prefixed = f"{self.QUERY_INSTRUCTION}{query}"
        result = await self.embed([prefixed])
        return result[0]

    def health_check(self) -> bool:
        try:
            self._load_model()
            return self._model is not None
        except Exception:
            return False


# ---------------------------------------------------------------------------
# OpenAI fallback
# ---------------------------------------------------------------------------

class OpenAIEmbeddingProvider(EmbeddingProvider):
    """OpenAI text-embedding-3-small (1536-dim). Requires OPENAI_API_KEY."""

    def __init__(self) -> None:
        self._client = None
        self._model = settings.OPENAI_EMBEDDING_MODEL

    @property
    def dim(self) -> int:
        return 1536

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
        return self._client

    async def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)

        client = self._get_client()
        response = await client.embeddings.create(
            model=self._model,
            input=texts,
        )
        embeddings = np.array(
            [d.embedding for d in response.data], dtype=np.float32
        )
        return embeddings

    def health_check(self) -> bool:
        if not settings.OPENAI_API_KEY:
            return False
        return True


# ---------------------------------------------------------------------------
# Dummy / hash-based fallback (zero deps, always works)
# ---------------------------------------------------------------------------

class DummyEmbeddingProvider(EmbeddingProvider):
    """Deterministic hash-based embeddings for development/testing.

    Uses a simple character n-gram hashing approach to produce 384-dim vectors
    without any ML models. NOT for production — just to demo the pipeline end-to-end.
    """

    def __init__(self, dim: int = 384) -> None:
        self._dim = dim
        self._rng = np.random.Generator(np.random.PCG64(42))  # fixed seed

    @property
    def dim(self) -> int:
        return self._dim

    async def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)

        result = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, text in enumerate(texts):
            result[i] = self._hash_embed(text)
        # Normalize
        norms = np.linalg.norm(result, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        result = result / norms
        return result

    def _hash_embed(self, text: str) -> np.ndarray:
        """Produce a deterministic 384-dim vector from a string via character n-grams."""
        import hashlib
        vec = np.zeros(self._dim, dtype=np.float32)
        # Character bigrams + trigrams
        text_lower = text.lower()
        for n in [2, 3]:
            for j in range(len(text_lower) - n + 1):
                ngram = text_lower[j:j + n]
                h = int(hashlib.md5(ngram.encode()).hexdigest()[:8], 16)
                idx = h % self._dim
                vec[idx] += 1.0
        # Also hash the whole text for global features
        full_hash = hashlib.sha256(text.encode()).digest()
        for k in range(min(self._dim, len(full_hash) * 8)):
            byte_idx = k // 8
            bit_idx = k % 8
            if byte_idx < len(full_hash) and (full_hash[byte_idx] >> bit_idx) & 1:
                vec[k] += 0.1
        return vec

    def health_check(self) -> bool:
        return True  # always works


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_embedding_provider: EmbeddingProvider | None = None


def get_embedding_provider() -> EmbeddingProvider:
    """Get or create the configured embedding provider (singleton).

    Fallback chain: local → openai → dummy (hash-based)
    """
    global _embedding_provider
    if _embedding_provider is None:
        backend = settings.EMBEDDING_BACKEND
        if backend == "openai":
            if settings.OPENAI_API_KEY:
                logger.info("Using OpenAI embeddings (%s)", settings.OPENAI_EMBEDDING_MODEL)
                _embedding_provider = OpenAIEmbeddingProvider()
            else:
                logger.warning("OpenAI backend selected but no API key — using dummy embeddings")
                _embedding_provider = DummyEmbeddingProvider()
        elif backend == "local":
            try:
                logger.info("Using local embeddings (%s)", settings.LOCAL_MODEL_NAME)
                _embedding_provider = LocalEmbeddingProvider()
                if not _embedding_provider.health_check():
                    raise RuntimeError("Local embedding provider health check failed")
            except Exception as exc:
                logger.warning("Local embeddings unavailable (%s), trying fallbacks", exc)
                if settings.OPENAI_API_KEY:
                    logger.info("Falling back to OpenAI embeddings")
                    _embedding_provider = OpenAIEmbeddingProvider()
                else:
                    logger.warning("No OpenAI key — using dummy hash-based embeddings")
                    _embedding_provider = DummyEmbeddingProvider()
        else:
            logger.info("Using dummy hash-based embeddings (backend=%s)", backend)
            _embedding_provider = DummyEmbeddingProvider()
    return _embedding_provider


def reset_embedding_provider() -> None:
    """Reset the singleton (useful for testing)."""
    global _embedding_provider
    _embedding_provider = None
