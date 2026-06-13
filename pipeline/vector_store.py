"""Vector store abstraction — ChromaDB primary, numpy+aiosqlite fallback.

Both backends support:
  - add(records, embeddings) → int
  - search(query_embedding, top_k, filters) → list[(record, score)]
  - get_existing_keys() / get_existing_hashes()
  - count()
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np

from config import settings
from pipeline.models import (
    Commodity,
    DataRecord,
    Language,
    NewsArticle,
    PolicyDocument,
    PriceRecord,
    SourceCategory,
    SourceType,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Type alias for search results
# ---------------------------------------------------------------------------

SearchResult = tuple[DataRecord, float]  # (record, relevance_score)


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------

class VectorStore(ABC):
    """Abstract vector store for mining data records."""

    @abstractmethod
    async def add(self, records: list[DataRecord], embeddings: np.ndarray) -> int:
        """Add records with their embeddings. Returns number added."""
        ...

    @abstractmethod
    async def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        source_filter: list[str] | None = None,
        date_from: datetime | date | None = None,
        date_to: datetime | date | None = None,
    ) -> list[SearchResult]:
        """Search by embedding vector with optional metadata filters."""
        ...

    @abstractmethod
    async def get_existing_keys(self) -> set[str]:
        """Get all primary keys currently in the store (for dedup)."""
        ...

    @abstractmethod
    async def get_existing_hashes(self) -> set[str]:
        """Get all content hashes currently in the store (for dedup)."""
        ...

    @abstractmethod
    async def count(self) -> int:
        """Total number of records in the store."""
        ...

    @abstractmethod
    def health_check(self) -> bool:
        """Check if the store is operational."""
        ...


# ---------------------------------------------------------------------------
# ChromaDB backend
# ---------------------------------------------------------------------------

class ChromaVectorStore(VectorStore):
    """ChromaDB persistent vector store with metadata filtering."""

    def __init__(self) -> None:
        self._client = None
        self._collection = None
        self._collection_name = settings.CHROMA_COLLECTION_NAME
        self._persist_dir = str(settings.CHROMA_DIR)

    def _ensure_client(self) -> None:
        if self._client is not None:
            return
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            self._client = chromadb.PersistentClient(
                path=self._persist_dir,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            self._collection = self._client.get_or_create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(
                "ChromaDB initialized: %s (%d documents)",
                self._collection_name,
                self._collection.count(),
            )
        except ImportError:
            raise ImportError("chromadb not installed. Install with: pip install chromadb")

    async def add(self, records: list[DataRecord], embeddings: np.ndarray) -> int:
        if not records:
            return 0

        self._ensure_client()
        assert self._collection is not None

        ids: list[str] = []
        metadatas: list[dict[str, Any]] = []
        documents: list[str] = []

        for rec in records:
            ids.append(rec.id)
            metadatas.append(self._record_to_metadata(rec))
            documents.append(self._record_to_text(rec))

        # Normalize embeddings to unit vectors for cosine similarity
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        embeddings = embeddings / norms

        self._collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            metadatas=metadatas,
            documents=documents,
        )
        logger.info("ChromaDB: added %d records", len(records))
        return len(records)

    async def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        source_filter: list[str] | None = None,
        date_from: datetime | date | None = None,
        date_to: datetime | date | None = None,
    ) -> list[SearchResult]:
        self._ensure_client()
        assert self._collection is not None

        # Normalize query
        norm = np.linalg.norm(query_embedding)
        if norm > 0:
            query_embedding = query_embedding / norm

        # Build ChromaDB where filter
        where: dict[str, Any] = {}
        if source_filter:
            where["source"] = {"$in": source_filter}
        if date_from:
            where["date_for_filter"] = where.get("date_for_filter", {})
            where["date_for_filter"]["$gte"] = self._date_to_str(date_from)
        if date_to:
            where["date_for_filter"] = where.get("date_for_filter", {})
            where["date_for_filter"]["$lte"] = self._date_to_str(date_to)

        raw = self._collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            where=where if where else None,
            include=["metadatas", "documents", "distances"],
        )

        results: list[SearchResult] = []
        if raw["ids"] and raw["ids"][0]:
            for i, doc_id in enumerate(raw["ids"][0]):
                metadata = raw["metadatas"][0][i] if raw["metadatas"] else {}
                document = raw["documents"][0][i] if raw["documents"] else ""
                distance = raw["distances"][0][i] if raw["distances"] else 0.0
                score = 1.0 - distance  # cosine distance → similarity

                record = self._metadata_to_record(metadata, document)
                results.append((record, score))

        return results

    async def get_existing_keys(self) -> set[str]:
        self._ensure_client()
        assert self._collection is not None

        keys: set[str] = set()
        # ChromaDB doesn't have a "get all keys" — we iterate via get()
        # For large collections, this should be cached in memory
        try:
            result = self._collection.get(include=["metadatas"])
            if result["metadatas"]:
                for m in result["metadatas"]:
                    if m and "primary_key" in m:
                        keys.add(m["primary_key"])
        except Exception as exc:
            logger.warning("Failed to get existing keys from ChromaDB: %s", exc)
        return keys

    async def get_existing_hashes(self) -> set[str]:
        self._ensure_client()
        assert self._collection is not None

        hashes: set[str] = set()
        try:
            result = self._collection.get(include=["metadatas"])
            if result["metadatas"]:
                for m in result["metadatas"]:
                    if m and "content_hash" in m:
                        hashes.add(m["content_hash"])
        except Exception as exc:
            logger.warning("Failed to get existing hashes from ChromaDB: %s", exc)
        return hashes

    async def count(self) -> int:
        self._ensure_client()
        assert self._collection is not None
        return self._collection.count()

    def health_check(self) -> bool:
        try:
            self._ensure_client()
            return self._collection is not None
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _record_to_metadata(rec: DataRecord) -> dict[str, Any]:
        """Convert a DataRecord to ChromaDB metadata dict."""
        meta: dict[str, Any] = {
            "primary_key": rec.primary_key,
            "content_hash": rec.content_hash if hasattr(rec, "content_hash") else "",
            "source": str(rec.source) if hasattr(rec, "source") else "",
            "category": str(rec.category.value),
        }

        # Date field for filtering
        if isinstance(rec, (NewsArticle, PolicyDocument)) and rec.published_date:
            meta["published_date"] = rec.published_date.isoformat()
            meta["date_for_filter"] = rec.published_date.strftime("%Y-%m-%d")
        elif isinstance(rec, PriceRecord):
            meta["date_for_filter"] = rec.date.isoformat()
            meta["commodity"] = rec.commodity.value
            meta["price"] = rec.price
            meta["currency"] = rec.currency

        # Truncate title (ChromaDB metadata has size limits)
        if hasattr(rec, "title"):
            meta["title"] = rec.title[:500] if rec.title else ""

        # URL
        if hasattr(rec, "url"):
            meta["url"] = rec.url[:1000] if rec.url else ""
        elif hasattr(rec, "source_url"):
            meta["url"] = rec.source_url[:1000] if rec.source_url else ""

        return meta

    @staticmethod
    def _record_to_text(rec: DataRecord) -> str:
        """Convert a DataRecord to searchable text for ChromaDB."""
        return rec.text_for_embedding()

    @staticmethod
    def _metadata_to_record(meta: dict[str, Any], document: str) -> DataRecord:
        """Reconstruct a DataRecord from ChromaDB metadata + document."""
        category = meta.get("category", "news")
        source_str = meta.get("source", "")

        # Parse source type
        try:
            source = SourceType(source_str)
        except ValueError:
            source = SourceType.MINING_COM

        if category == "price":
            commodity = Commodity(meta.get("commodity", "copper"))
            d = date.fromisoformat(meta.get("date_for_filter", "2000-01-01"))
            return PriceRecord(
                id=meta.get("id", ""),
                commodity=commodity,
                price=float(meta.get("price", 0)),
                currency=meta.get("currency", "USD"),
                unit="tonne",
                exchange=source,
                date=d,
                source_url=meta.get("url", ""),
                content_hash=meta.get("content_hash", ""),
            )
        elif category == "policy":
            return PolicyDocument(
                id=meta.get("id", ""),
                title=meta.get("title", ""),
                url=meta.get("url", ""),
                source=source,
                body=document,
                summary=document[:300] if document else "",
                language=Language.ZH if "zh" in str(meta.get("source", "")) else Language.EN,
                content_hash=meta.get("content_hash", ""),
            )
        else:
            return NewsArticle(
                id=meta.get("id", ""),
                title=meta.get("title", ""),
                url=meta.get("url", ""),
                source=source,
                body=document,
                summary=document[:300] if document else "",
                language=Language.EN,
                content_hash=meta.get("content_hash", ""),
            )

    @staticmethod
    def _date_to_str(d: datetime | date) -> str:
        if isinstance(d, datetime):
            return d.strftime("%Y-%m-%d")
        return d.isoformat()


# ---------------------------------------------------------------------------
# NumpyArrayStore fallback (pure Python, zero C-extension risk)
# ---------------------------------------------------------------------------

class NumpyArrayStore(VectorStore):
    """Pure-Python vector store using numpy memmap + aiosqlite for metadata.

    Scales adequately for 600–10,000 records with brute-force cosine search.
    """

    def __init__(self) -> None:
        self._data_path: Path = settings.DATA_DIR / "vectors"
        self._data_path.mkdir(parents=True, exist_ok=True)

        self._embeddings: np.ndarray | None = None       # (n, dim) memmap
        self._records: list[DataRecord] = []              # in-memory record list
        self._metadata_file: Path = self._data_path / "metadata.jsonl"
        # Use a timestamped filename to avoid Windows file lock issues
        import time as _time
        self._embeddings_file: Path = self._data_path / f"embeddings_{int(_time.time())}.npy"

        self._load_from_disk()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load_from_disk(self) -> None:
        """Load existing records and embeddings from disk."""
        # Load metadata
        if self._metadata_file.exists():
            with open(self._metadata_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            data = json.loads(line)
                            rec = self._dict_to_record(data)
                            self._records.append(rec)
                        except Exception as exc:
                            logger.warning("Failed to deserialize record: %s", exc)

        # Load embeddings
        # Find the latest embeddings file
        emb_files = sorted(self._data_path.glob("embeddings_*.npy"))
        if emb_files:
            latest = emb_files[-1]
            self._embeddings = np.load(str(latest))
            self._embeddings_file = latest
            logger.info("NumpyArrayStore: loaded %d vectors from disk", len(self._embeddings))
        else:
            dim = settings.EMBEDDING_DIM
            self._embeddings = np.empty((0, dim), dtype=np.float32)

        logger.info("NumpyArrayStore: %d records loaded", len(self._records))

    def _save_to_disk(self) -> None:
        """Persist records and embeddings to disk."""
        import os as _os

        # Save metadata atomically
        meta_tmp = str(self._metadata_file) + ".tmp"
        with open(meta_tmp, "w", encoding="utf-8") as f:
            for rec in self._records:
                f.write(self._record_to_dict(rec) + "\n")
        if _os.path.exists(self._metadata_file):
            _os.unlink(self._metadata_file)
        _os.rename(meta_tmp, self._metadata_file)

        # Save embeddings (unique filename each time — no lock issues)
        if self._embeddings is not None and len(self._embeddings) > 0:
            np.save(str(self._embeddings_file), self._embeddings)

    # ------------------------------------------------------------------
    # VectorStore API
    # ------------------------------------------------------------------

    async def add(self, records: list[DataRecord], embeddings: np.ndarray) -> int:
        if not records:
            return 0
        if embeddings.shape[0] != len(records):
            raise ValueError(
                f"Shape mismatch: {len(records)} records vs {embeddings.shape[0]} embeddings"
            )

        # Normalize
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        embeddings = embeddings / norms

        if self._embeddings is None or len(self._embeddings) == 0:
            self._embeddings = embeddings.astype(np.float32)
        else:
            self._embeddings = np.vstack([self._embeddings, embeddings.astype(np.float32)])

        self._records.extend(records)
        self._save_to_disk()

        logger.info("NumpyArrayStore: added %d records (total: %d)", len(records), len(self._records))
        return len(records)

    async def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        source_filter: list[str] | None = None,
        date_from: datetime | date | None = None,
        date_to: datetime | date | None = None,
    ) -> list[SearchResult]:
        if self._embeddings is None or len(self._embeddings) == 0:
            return []

        # Normalize query
        norm = np.linalg.norm(query_embedding)
        if norm > 0:
            query_embedding = query_embedding / norm

        # Cosine similarity
        scores = np.dot(self._embeddings, query_embedding)

        # Build mask for filters
        mask = np.ones(len(self._records), dtype=bool)
        for i, rec in enumerate(self._records):
            if source_filter:
                src = str(getattr(rec, "source", ""))
                if src not in source_filter:
                    mask[i] = False
            if date_from or date_to:
                d = self._get_record_date(rec)
                if d:
                    if date_from and d < self._to_date(date_from):
                        mask[i] = False
                    if date_to and d > self._to_date(date_to):
                        mask[i] = False

        # Apply mask to scores and get top-k indices
        masked_scores = np.where(mask, scores, -np.inf)
        if len(masked_scores) == 0 or np.all(np.isneginf(masked_scores)):
            return []

        top_indices = np.argsort(masked_scores)[-top_k:][::-1]

        results: list[SearchResult] = []
        for idx in top_indices:
            if masked_scores[idx] > -np.inf:
                results.append((self._records[int(idx)], float(scores[int(idx)])))

        return results

    async def get_existing_keys(self) -> set[str]:
        return {rec.primary_key for rec in self._records}

    async def get_existing_hashes(self) -> set[str]:
        hashes: set[str] = set()
        for rec in self._records:
            h = getattr(rec, "content_hash", "")
            if h:
                hashes.add(h)
        return hashes

    async def count(self) -> int:
        return len(self._records)

    def health_check(self) -> bool:
        return True  # pure Python, always works

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _record_to_dict(rec: DataRecord) -> str:
        return rec.model_dump_json()

    @staticmethod
    def _dict_to_record(data: dict[str, Any]) -> DataRecord:
        """Deserialize a dict back to the correct model type."""
        cat = data.get("category", "news")
        if cat == SourceCategory.PRICE:
            return PriceRecord(**data)
        elif cat == SourceCategory.POLICY:
            return PolicyDocument(**data)
        else:
            return NewsArticle(**data)

    @staticmethod
    def _get_record_date(rec: DataRecord) -> date | None:
        if isinstance(rec, (NewsArticle, PolicyDocument)):
            pd_ = rec.published_date
            if pd_:
                return pd_.date() if hasattr(pd_, "date") else pd_
        elif isinstance(rec, PriceRecord):
            return rec.date
        return None

    @staticmethod
    def _to_date(d: datetime | date) -> date:
        if isinstance(d, datetime):
            return d.date()
        return d


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_store: VectorStore | None = None


def get_vector_store() -> VectorStore:
    """Get or create the configured vector store (singleton)."""
    global _store
    if _store is None:
        backend = settings.VECTOR_STORE_BACKEND
        if backend == "numpy":
            logger.info("Using NumpyArrayStore (pure Python fallback)")
            _store = NumpyArrayStore()
        else:
            try:
                logger.info("Using ChromaDB vector store")
                _store = ChromaVectorStore()
                if not _store.health_check():
                    raise RuntimeError("ChromaDB health check failed")
            except Exception as exc:
                logger.warning("ChromaDB unavailable (%s), falling back to NumpyArrayStore", exc)
                _store = NumpyArrayStore()
    return _store


def reset_vector_store() -> None:
    """Reset the singleton (useful for testing)."""
    global _store
    _store = None
