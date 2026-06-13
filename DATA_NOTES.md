# DATA_NOTES — Mining Data Aggregation Pipeline

## Overview

This pipeline aggregates data from 3 source categories into a unified vector store
with natural language query support. Each pipeline run targets ≥30 days of history
and ≥200 records per source (total ≥600).

## Data Sources

| # | Category | Sources | Access Method | Language |
|---|----------|---------|---------------|----------|
| 1 | Mining News | mining.com, S&P Global Mining | RSS feeds → full-text scrape | EN |
| 2 | Critical Minerals Policy | 中国稀土集团官网, AU DISR | HTML scraping | ZH, EN |
| 3 | Commodity Prices | LME, SHFE, 上海钢联 | Public pages / API | EN, ZH |

## Schemas

### NewsArticle (`pipeline/models.py`)

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| id | UUID | auto | Unique record ID |
| title | str | yes | Article headline |
| url | str | yes | **Primary key** (normalized: lowercase, strip trailing `/`) |
| source | SourceType | yes | `mining_com` or `sp_global` |
| published_date | datetime? | no | Parsed from RSS pubDate |
| scraped_date | datetime | auto | When the article was fetched |
| body | str | no | Full article text (cleaned, HTML stripped, max 10k chars) |
| summary | str | no | First 300 chars of body or RSS description |
| keywords | list[str] | auto | Extracted keywords (mining terms, acronyms, proper nouns) |
| language | Language | auto | `en` or `zh` (detected from text) |
| content_hash | str | auto | SHA-256 of `title \| first_500_chars_of_body` |
| primary_key | str | computed | Normalized URL |

### PolicyDocument (`pipeline/models.py`)

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| id | UUID | auto | Unique record ID |
| title | str | yes | Policy document title |
| url | str | yes | **Primary key** (normalized URL) |
| source | SourceType | yes | `cre_ol` (中国稀土) or `au_disf` (AU DISR) |
| published_date | datetime? | no | If extractable from page |
| scraped_date | datetime | auto | When the document was fetched |
| body | str | no | Full text (boilerplate removed, max 10k chars) |
| summary | str | no | First 300 chars of body |
| keywords | list[str] | auto | Extracted keywords |
| language | Language | auto | Default `zh` for CRE, `en` for DISR |
| content_hash | str | auto | SHA-256 of `title \| first_500_chars_of_body` |
| primary_key | str | computed | Normalized URL |

### PriceRecord (`pipeline/models.py`)

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| id | UUID | auto | Unique record ID |
| commodity | Commodity | yes | `copper`, `zinc`, `nickel`, `lithium`, `iron_ore` |
| price | float | yes | Numeric price value |
| currency | str | yes | `USD`, `CNY`, `AUD` (default: USD) |
| unit | str | yes | `tonne`, `lb`, `kg` (default: tonne) |
| exchange | SourceType | yes | `lme`, `shfe`, `mysteel` |
| date | date | yes | Trading date |
| contract_month | str? | no | e.g. `"2026-07"` for futures contracts |
| source_url | str | no | Source page URL |
| content_hash | str | auto | SHA-256 of `primary_key \| price` |
| primary_key | str | computed | **Composite**: `commodity\|date\|exchange` |

## Primary Keys & Uniqueness

| Record Type | Primary Key | Uniqueness Guarantee |
|-------------|-------------|---------------------|
| NewsArticle | Normalized URL | One article per URL (no duplicate URLs) |
| PolicyDocument | Normalized URL | One document per URL |
| PriceRecord | `commodity\|date\|exchange` | One price per commodity per day per exchange |

**URL normalization rules:**
- Convert to lowercase
- Strip trailing `/`
- Strip `www.` prefix (for some domains)
- Remove tracking query params (`?utm_*`, `?ref=*`)

## Deduplication Strategy (3-Pass)

### Pass 1: Primary Key Match
- Exact match on normalized URL (NewsArticle, PolicyDocument) or composite key (PriceRecord)
- **Action**: Skip (hard duplicate)

### Pass 2: Content Hash Match
- SHA-256 of `title | first_500_chars_of_body`
- Catches identical articles scraped from different URLs or re-published content
- **Action**: Skip (hard duplicate)

### Pass 3: Fuzzy Title Match
- `rapidfuzz.token_set_ratio` ≥ 0.85 (configurable via `DEDUP_FUZZY_THRESHOLD`)
- Only compares records within ±3 day window (`DEDUP_FUZZY_DAY_WINDOW`)
- **Action**: Keep record with longer body (near-duplicate)

## Data Flow

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│  Scrapers   │ →  │  Cleaners   │ →  │   Dedup     │
│  (3 sources)│    │  (3 types)  │    │  (3 passes) │
└─────────────┘    └─────────────┘    └─────────────┘
                                             ↓
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│  /query API │ ←  │  Retriever  │ ←  │  Vector DB  │
│  (FastAPI)  │    │  (embed+fmt)│    │  (ChromaDB) │
└─────────────┘    └─────────────┘    └─────────────┘
```

## Vector Store Backends

| Backend | Config Value | When to Use |
|---------|-------------|-------------|
| ChromaDB | `chromadb` | Production (persistent, metadata filtering, fast HNSW index) |
| NumpyArrayStore | `numpy` | Development / fallback (pure Python, zero deps beyond numpy) |

Switch via `.env`: `VECTOR_STORE_BACKEND=chromadb|numpy`

## Embedding Backends

| Backend | Config Value | Dim | Multilingual | Network |
|---------|-------------|-----|--------------|---------|
| BAAI/bge-small-zh-v1.5 | `local` | 384 | Yes (ZH-optimized) | None |
| OpenAI text-embedding-3-small | `openai` | 1536 | Yes | Required |

Switch via `.env`: `EMBEDDING_BACKEND=local|openai`

## File Storage

```
data/
├── raw/                    # Raw scraper JSONL dumps (never modified after write)
│   ├── mining_news/        # {timestamp}.jsonl
│   ├── policy/             # {timestamp}.jsonl
│   └── prices/             # {timestamp}.jsonl
├── cleaned/                # Cleaned JSONL (post-cleaning, pre-dedup)
│   ├── news/
│   ├── policy/
│   └── prices/
├── chroma_db/              # ChromaDB persistent storage
├── vectors/                # NumpyArrayStore files (metadata.jsonl + embeddings.npy)
└── cache/                  # httpx cache
```

## Price Range Validation

Plausible ranges used by PriceCleaner:

| Commodity | Min | Max | Unit |
|-----------|-----|-----|------|
| Copper | $5,000 | $15,000 | USD/tonne |
| Zinc | $1,500 | $5,000 | USD/tonne |
| Nickel | $10,000 | $30,000 | USD/tonne |
| Lithium | ¥50,000 | ¥600,000 | CNY/tonne |
| Iron Ore | $50 | $250 | CNY/tonne |

Values outside these ranges trigger a warning but are NOT dropped.
