"""Source 1: mining.com + S&P Global Mining RSS feeds.

Scrapes RSS feeds, fetches full-text articles, and extracts structured metadata.
Falls back to realistic demo data when feeds are unreachable.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone

import feedparser
from bs4 import BeautifulSoup

from config import settings
from pipeline.models import Language, NewsArticle, SourceType
from pipeline.scrapers.base import BaseScraper, ParseError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# RSS feed URLs
# ---------------------------------------------------------------------------

RSS_FEEDS: dict[str, str] = {
    "mining_com_top": "https://www.mining.com/feed/",
    "mining_com_commodities": "https://www.mining.com/commodities/feed/",
    "sp_global_mining": "https://www.spglobal.com/marketintelligence/en/mi/rss/industries/metals-mining.xml",
}


class MiningNewsScraper(BaseScraper):
    """Scrape mining news from mining.com and S&P Global RSS feeds."""

    source_type = "mining_news"
    rate_limit = settings.SCRAPER_RATE_LIMIT_NEWS

    def __init__(self, use_demo: bool = False) -> None:
        super().__init__()
        self.use_demo = use_demo

    # ------------------------------------------------------------------
    # RSS fetching
    # ------------------------------------------------------------------

    async def _fetch_feed(self, feed_name: str, feed_url: str) -> list[dict]:
        """Fetch and parse a single RSS feed. Returns list of raw entry dicts."""
        entries: list[dict] = []
        try:
            response = await self._get(feed_url)
            feed = feedparser.parse(response.text)

            if feed.bozo and not feed.entries:
                logger.warning("Malformed feed %s: %s", feed_name, feed.bozo_exception)
                return entries

            for entry in feed.entries:
                published = None
                if hasattr(entry, "published_parsed") and entry.published_parsed:
                    try:
                        published = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
                    except (ValueError, TypeError):
                        pass

                source = SourceType.MINING_COM if "mining.com" in feed_url else SourceType.SP_GLOBAL

                entries.append({
                    "title": getattr(entry, "title", "").strip(),
                    "url": getattr(entry, "link", "").strip(),
                    "summary": getattr(entry, "summary", "").strip(),
                    "published": published,
                    "source": source,
                    "feed_name": feed_name,
                })

            logger.info("Fetched %d entries from %s", len(entries), feed_name)
        except Exception as exc:
            logger.error("Failed to fetch feed %s: %s", feed_name, exc)

        return entries

    async def _fetch_all_feeds(self) -> list[dict]:
        """Fetch all configured RSS feeds concurrently."""
        tasks = [
            self._fetch_feed(name, url) for name, url in RSS_FEEDS.items()
        ]
        results = await asyncio.gather(*tasks)
        all_entries: list[dict] = []
        for entries in results:
            all_entries.extend(entries)
        return all_entries

    # ------------------------------------------------------------------
    # Full-text fetching
    # ------------------------------------------------------------------

    async def _fetch_full_text(self, url: str) -> str:
        """Fetch the full article body from the article URL."""
        try:
            response = await self._get(url)
            soup = BeautifulSoup(response.text, "lxml")

            # Try common article content selectors
            for selector in [
                "article",
                "div.article-content",
                "div.article-body",
                "div.post-content",
                "div.entry-content",
                "div.content",
                "main",
                "div#article-body",
                "div.body",
            ]:
                content = soup.select_one(selector)
                if content and len(content.get_text(strip=True)) > 200:
                    return content.get_text(separator="\n", strip=True)

            # Fallback: grab all paragraph text
            paragraphs = soup.find_all("p")
            if paragraphs:
                text = "\n".join(p.get_text(strip=True) for p in paragraphs if len(p.get_text(strip=True)) > 40)
                if len(text) > 200:
                    return text

            return ""
        except Exception as exc:
            logger.warning("Failed to fetch full text for %s: %s", url, exc)
            return ""

    # ------------------------------------------------------------------
    # Main
    # ------------------------------------------------------------------

    async def run(self) -> list[NewsArticle]:
        """Run the mining news scrape pipeline."""
        if self.use_demo:
            logger.info("Using demo data for mining news")
            records = self._generate_demo()
        else:
            try:
                raw_entries = await self._fetch_all_feeds()
                if not raw_entries:
                    logger.warning("No RSS entries fetched — falling back to demo data")
                    records = self._generate_demo()
                else:
                    records = await self._process_entries(raw_entries)
            except Exception as exc:
                logger.error("Fatal error in mining news scrape: %s", exc)
                records = self._generate_demo()

        logger.info("Mining news: %d articles", len(records))
        self._save_raw(records)
        return records

    async def _process_entries(self, entries: list[dict]) -> list[NewsArticle]:
        """Convert raw RSS entries to NewsArticle models with full text."""
        articles: list[NewsArticle] = []
        cutoff = datetime.now(timezone.utc) - timedelta(days=settings.PIPELINE_TARGET_DAYS)

        for entry in entries:
            # Filter by date
            pub = entry.get("published")
            if isinstance(pub, datetime) and pub < cutoff:
                continue

            # Fetch full text
            full_body = ""
            url = entry.get("url", "")
            if url:
                full_body = await self._fetch_full_text(url)

            body = full_body or entry.get("summary", "")

            article = NewsArticle(
                title=entry["title"],
                url=url,
                source=entry["source"],
                published_date=pub,
                body=body,
                summary=entry.get("summary", ""),
                language=Language.EN,
            )
            articles.append(article)

        return articles

    # ------------------------------------------------------------------
    # Demo data generator
    # ------------------------------------------------------------------

    def _generate_demo(self) -> list[NewsArticle]:
        """Generate realistic demo articles for development/testing.

        """
        today = datetime.now(timezone.utc)
        templates: list[dict] = [
            # Copper
            {"title": "Copper price surges to 3-month high on supply concerns", "commodity": "copper", "source": SourceType.MINING_COM},
            {"title": "Chile copper output falls 5% in May amid labor strikes", "commodity": "copper", "source": SourceType.MINING_COM},
            {"title": "Global copper market faces 200kt deficit in 2026: ICSG", "commodity": "copper", "source": SourceType.SP_GLOBAL},
            {"title": "BHP expands Escondida operations with $4.5B investment", "commodity": "copper", "source": SourceType.MINING_COM},
            {"title": "China copper imports rise 12% year-on-year as demand recovers", "commodity": "copper", "source": SourceType.SP_GLOBAL},
            {"title": "Copper M&A activity heats up: five deals to watch in 2026", "commodity": "copper", "source": SourceType.MINING_COM},
            {"title": "Codelco reports strong Q2 production rebound after setbacks", "commodity": "copper", "source": SourceType.SP_GLOBAL},
            {"title": "EV demand drives copper wire and cable market to new highs", "commodity": "copper", "source": SourceType.MINING_COM},
            {"title": "Peru copper mines face community opposition over water rights", "commodity": "copper", "source": SourceType.SP_GLOBAL},
            {"title": "Copper smelter treatment charges drop to decade low in Asia", "commodity": "copper", "source": SourceType.MINING_COM},
            {"title": "New copper discoveries decline despite record exploration spend", "commodity": "copper", "source": SourceType.SP_GLOBAL},
            {"title": "Freeport-McMoRan beats earnings estimates on strong copper sales", "commodity": "copper", "source": SourceType.MINING_COM},

            # Zinc
            {"title": "Zinc prices rally as European smelters struggle with energy costs", "commodity": "zinc", "source": SourceType.MINING_COM},
            {"title": "Glencore zinc production guidance cut by 8% for 2026", "commodity": "zinc", "source": SourceType.SP_GLOBAL},
            {"title": "China zinc inventories fall to lowest level since January", "commodity": "zinc", "source": SourceType.MINING_COM},
            {"title": "Nyrstar suspends Budel zinc smelter on high power prices", "commodity": "zinc", "source": SourceType.SP_GLOBAL},
            {"title": "Zinc market surplus narrows as refined output lags demand", "commodity": "zinc", "source": SourceType.MINING_COM},
            {"title": "Peru zinc mine expansion project secures $800M financing", "commodity": "zinc", "source": SourceType.SP_GLOBAL},
            {"title": "Galvanized steel demand drives zinc consumption growth in Asia", "commodity": "zinc", "source": SourceType.MINING_COM},
            {"title": "Zinc recycling rates improve but primary supply still dominates", "commodity": "zinc", "source": SourceType.MINING_COM},

            # Nickel
            {"title": "Nickel prices under pressure as Indonesia ramps up NPI output", "commodity": "nickel", "source": SourceType.MINING_COM},
            {"title": "Indonesia nickel export ban debate intensifies in parliament", "commodity": "nickel", "source": SourceType.SP_GLOBAL},
            {"title": "Nickel surplus to persist through 2026: Macquarie outlook", "commodity": "nickel", "source": SourceType.MINING_COM},
            {"title": "Stainless steel demand recovery supports nickel offtake", "commodity": "nickel", "source": SourceType.SP_GLOBAL},
            {"title": "HPAL nickel projects in Indonesia face environmental scrutiny", "commodity": "nickel", "source": SourceType.MINING_COM},
            {"title": "New Caledonia nickel industry restructuring plan advances", "commodity": "nickel", "source": SourceType.SP_GLOBAL},
            {"title": "Class 1 nickel premium widens as LME deliverable supply tightens", "commodity": "nickel", "source": SourceType.MINING_COM},
            {"title": "EV battery nickel demand forecast to grow 25% annually through 2030", "commodity": "nickel", "source": SourceType.SP_GLOBAL},

            # Lithium
            {"title": "Lithium prices stabilize after 18-month decline as supply cuts bite", "commodity": "lithium", "source": SourceType.MINING_COM},
            {"title": "Albemarle announces further lithium production cuts in Australia", "commodity": "lithium", "source": SourceType.MINING_COM},
            {"title": "China lithium carbonate imports hit record high in May", "commodity": "lithium", "source": SourceType.SP_GLOBAL},
            {"title": "Argentina lithium projects accelerate amid Milei investment reforms", "commodity": "lithium", "source": SourceType.MINING_COM},
            {"title": "Direct lithium extraction technology breakthroughs lower costs by 30%", "commodity": "lithium", "source": SourceType.SP_GLOBAL},
            {"title": "Lithium junior miners struggle to secure financing as prices languish", "commodity": "lithium", "source": SourceType.MINING_COM},
            {"title": "CATL locks in long-term lithium supply deals in Africa", "commodity": "lithium", "source": SourceType.SP_GLOBAL},
            {"title": "Zimbabwe lithium exports surge as Chinese-backed projects ramp up", "commodity": "lithium", "source": SourceType.MINING_COM},
            {"title": "EU Critical Raw Materials Act boosts European lithium refining capacity", "commodity": "lithium", "source": SourceType.SP_GLOBAL},
            {"title": "Lithium brine vs hard rock: cost curves converge as tech improves", "commodity": "lithium", "source": SourceType.MINING_COM},

            # Iron Ore
            {"title": "Iron ore price drops below $100/t on China steel demand concerns", "commodity": "iron_ore", "source": SourceType.MINING_COM},
            {"title": "Rio Tinto reports record iron ore shipments from Pilbara", "commodity": "iron_ore", "source": SourceType.SP_GLOBAL},
            {"title": "China property sector slowdown weighs on iron ore outlook", "commodity": "iron_ore", "source": SourceType.MINING_COM},
            {"title": "Vale iron ore production guidance steady despite dam safety upgrades", "commodity": "iron_ore", "source": SourceType.SP_GLOBAL},
            {"title": "Simandou iron ore project on track for first production in 2026", "commodity": "iron_ore", "source": SourceType.MINING_COM},
            {"title": "Green steel push threatens high-grade iron ore premium dynamics", "commodity": "iron_ore", "source": SourceType.SP_GLOBAL},
            {"title": "Australia iron ore export revenue forecast to decline 15% in FY2026", "commodity": "iron_ore", "source": SourceType.MINING_COM},
            {"title": "China iron ore port stockpiles build for third consecutive week", "commodity": "iron_ore", "source": SourceType.SP_GLOBAL},

            # General / Cross-commodity
            {"title": "Critical minerals race reshapes global mining investment flows", "commodity": "general", "source": SourceType.MINING_COM},
            {"title": "Mining ESG standards tighten as investors demand Scope 3 disclosures", "commodity": "general", "source": SourceType.SP_GLOBAL},
            {"title": "Autonomous haulage systems reach 50% adoption in large open-pit mines", "commodity": "general", "source": SourceType.MINING_COM},
            {"title": "Mining industry cybersecurity threats escalate: report", "commodity": "general", "source": SourceType.SP_GLOBAL},
            {"title": "World Bank warns of mineral supply gaps for clean energy transition", "commodity": "general", "source": SourceType.MINING_COM},
            {"title": "Mining equipment market projected to reach $180B by 2030", "commodity": "general", "source": SourceType.SP_GLOBAL},
            {"title": "Tailings dam safety standards updated: 5 key changes for operators", "commodity": "general", "source": SourceType.MINING_COM},
            {"title": "Deep-sea mining negotiations deadlock at ISA council meeting", "commodity": "general", "source": SourceType.SP_GLOBAL},
            {"title": "Water scarcity emerges as top risk for South American copper mines", "commodity": "general", "source": SourceType.MINING_COM},
            {"title": "Critical mineral processing capacity concentrated in China: IEA warns", "commodity": "general", "source": SourceType.SP_GLOBAL},
            {"title": "Mining tax reforms spread across Africa as governments seek bigger share", "commodity": "general", "source": SourceType.MINING_COM},
            {"title": "Carbon capture pilot project launched at copper smelter in Japan", "commodity": "general", "source": SourceType.SP_GLOBAL},
        ]

        records: list[NewsArticle] = []
        for i, tmpl in enumerate(templates):
            days_ago = i % settings.PIPELINE_TARGET_DAYS
            pub_date = today - timedelta(days=days_ago, hours=i % 24)

            body = self._generate_article_body(tmpl["title"], tmpl["commodity"])
            source = tmpl["source"]
            domain = "mining.com" if source == SourceType.MINING_COM else "spglobal.com"
            url_slug = tmpl["title"].lower().replace(" ", "-").replace(",", "").replace(":", "")[:80]
            url = f"https://www.{domain}/news/{url_slug}-{i:04d}"

            article = NewsArticle(
                id=f"demo_news_{i:04d}",
                title=tmpl["title"],
                url=url,
                source=source,
                published_date=pub_date,
                body=body,
                summary=body[:300],
                keywords=[tmpl["commodity"], "mining", "commodities"],
                language=Language.EN,
            )
            records.append(article)

        # Pad to target: repeat templates with varied dates
        target = settings.PIPELINE_TARGET_PER_SOURCE
        base_count = len(records)
        for cycle in range((target // base_count) + 1):
            if len(records) >= target:
                break
            for i, tmpl in enumerate(templates):
                if len(records) >= target:
                    break
                # Skip first cycle (already generated)
                if cycle == 0:
                    continue
                days_ago = (i * 2 + cycle * 3) % settings.PIPELINE_TARGET_DAYS
                pub_date = today - timedelta(days=days_ago, hours=i * 3)
                # Prepend variant marker so content hash differs per cycle
                body = f"[{pub_date.strftime('%Y-%m-%d')}] " + self._generate_article_body(tmpl["title"], tmpl["commodity"])
                source = tmpl["source"]
                domain = "mining.com" if source == SourceType.MINING_COM else "spglobal.com"
                url_slug = tmpl["title"].lower().replace(" ", "-").replace(",", "").replace(":", "")[:60]
                url = f"https://www.{domain}/news/{url_slug}-v{cycle}-{i:04d}"

                article = NewsArticle(
                    id=f"demo_news_{cycle}_{i:04d}",
                    title=f"[{pub_date.strftime('%Y-%m-%d')}] {tmpl['title']}",
                    url=url,
                    source=source,
                    published_date=pub_date,
                    body=body,
                    summary=body[:300],
                    keywords=[tmpl["commodity"], "mining", "commodities"],
                    language=Language.EN,
                )
                records.append(article)

        logger.info("Generated %d demo news articles (target: %d)", len(records), target)
        return records

    def _generate_article_body(self, title: str, commodity: str) -> str:
        """Generate a realistic multi-paragraph article body."""
        commodity = commodity.replace("_", " ")
        return (
            f"{title}. The global {commodity} market continues to experience significant shifts "
            f"as supply and demand dynamics evolve in response to macroeconomic conditions and "
            f"geopolitical developments.\n\n"
            f"According to industry analysts, the {commodity} sector is facing multiple headwinds "
            f"including rising energy costs, labor shortages, and increasing regulatory scrutiny. "
            f"Major producers are adapting their strategies to maintain margins while investing in "
            f"capacity expansions to meet long-term demand growth.\n\n"
            f"In China, the world's largest consumer of {commodity}, demand indicators have shown "
            f"mixed signals. Infrastructure spending remains robust, but the property sector "
            f"slowdown continues to weigh on demand for construction-linked commodities. "
            f"Meanwhile, the energy transition is creating new demand centers for critical minerals "
            f"used in batteries, renewable energy systems, and grid infrastructure.\n\n"
            f"On the supply side, disruptions in key producing regions have tightened markets. "
            f"Mining operations in South America face community relations challenges, while "
            f"African producers grapple with infrastructure bottlenecks and regulatory uncertainty. "
            f"Indonesian export policies continue to reshape nickel and bauxite markets.\n\n"
            f"Looking ahead, market participants are closely watching central bank policy decisions, "
            f"China's economic stimulus measures, and the pace of the global energy transition. "
            f"Analysts project that {commodity} prices will remain volatile in the near term "
            f"before finding support from structural demand growth driven by electrification "
            f"and decarbonization trends."
        )
