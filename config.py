"""Application configuration via pydantic-settings. Reads from .env file."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- Paths ----
    DATA_DIR: Path = Path(__file__).parent / "data"
    RAW_DIR: Path = DATA_DIR / "raw"
    CLEANED_DIR: Path = DATA_DIR / "cleaned"
    CHROMA_DIR: Path = DATA_DIR / "chroma_db"
    CACHE_DIR: Path = DATA_DIR / "cache"

    # ---- Vector Store ----
    VECTOR_STORE_BACKEND: Literal["chromadb", "numpy"] = "chromadb"
    CHROMA_COLLECTION_NAME: str = "mining_docs"

    # ---- Embeddings ----
    EMBEDDING_BACKEND: Literal["local", "openai"] = "local"
    LOCAL_MODEL_NAME: str = "BAAI/bge-small-zh-v1.5"
    EMBEDDING_DIM: int = 384  # bge-small-zh = 384; openai = 1536
    EMBEDDING_BATCH_SIZE: int = 32

    # ---- OpenAI fallback ----
    OPENAI_API_KEY: str = ""
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"

    # ---- Scraping ----
    SCRAPER_TIMEOUT: float = 30.0
    SCRAPER_MAX_RETRIES: int = 3
    SCRAPER_RATE_LIMIT_NEWS: float = 1.0      # requests/sec for news RSS
    SCRAPER_RATE_LIMIT_POLICY: float = 2.0     # requests/sec for Chinese gov sites
    SCRAPER_RATE_LIMIT_PRICE: float = 1.5      # requests/sec for price APIs
    SCRAPER_USER_AGENTS: list[str] = [
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:133.0) Gecko/20100101 Firefox/133.0",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Safari/605.1.15",
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36 Edg/130.0.0.0",
        "Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Mobile/15E148 Safari/604.1",
        "Mozilla/5.0 (iPad; CPU OS 18_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Mobile/15E148 Safari/604.1",
        "Mozilla/5.0 (Linux; Android 14; Pixel 8 Pro) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.6778.135 Mobile Safari/537.36",
    ]

    # ---- Pipeline ----
    PIPELINE_TARGET_DAYS: int = 30
    PIPELINE_TARGET_PER_SOURCE: int = 200

    # ---- Dedup ----
    DEDUP_FUZZY_THRESHOLD: float = 0.85
    DEDUP_FUZZY_DAY_WINDOW: int = 3

    # ---- Serve ----
    SERVE_DEFAULT_TOP_K: int = 5
    SERVE_MAX_TOP_K: int = 50

    # ---- Eval ----
    EVAL_LLM_MODEL: str = "gpt-4o-mini"


settings = Settings()
