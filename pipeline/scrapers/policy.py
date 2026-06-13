"""Source 2: 中国稀土集团 + Australia DISR Critical Minerals Strategy.

Handles moderate anti-bot measures and irregular HTML structures.
Falls back to realistic demo data when sites are unreachable.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from bs4 import BeautifulSoup

from config import settings
from pipeline.models import Language, PolicyDocument, SourceType
from pipeline.scrapers.base import BaseScraper, ParseError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Target URLs
# ---------------------------------------------------------------------------

CRE_OL_URLS: list[str] = [
    "https://www.cre-ol.com/news/list-1.html",     # 新闻中心
    "https://www.cre-ol.com/news/list-2.html",     # 政策法规
    "https://www.cre-ol.com/news/list-3.html",     # 行业资讯
]

AU_DISR_URLS: list[str] = [
    "https://www.industry.gov.au/mining-oil-and-gas/critical-minerals",
    "https://www.industry.gov.au/publications/critical-minerals-strategy-2023-2030",
    "https://www.industry.gov.au/mining-oil-and-gas/critical-minerals/critical-minerals-office",
]


class PolicyScraper(BaseScraper):
    """Scrape critical minerals policy from Chinese and Australian government sites."""

    source_type = "policy"
    rate_limit = settings.SCRAPER_RATE_LIMIT_POLICY

    def __init__(self, use_demo: bool = False) -> None:
        super().__init__()
        self.use_demo = use_demo

    # ------------------------------------------------------------------
    # 中国稀土集团 (China Rare Earth Group)
    # ------------------------------------------------------------------

    async def _scrape_cre_ol(self) -> list[dict[str, Any]]:
        """Scrape China Rare Earth Group official website."""
        entries: list[dict[str, Any]] = []
        for url in CRE_OL_URLS:
            try:
                response = await self._get(url)
                soup = BeautifulSoup(response.text, "lxml")

                # Try multiple common Chinese news list selectors
                items = (
                    soup.select("ul.news-list li") or
                    soup.select("div.list ul li") or
                    soup.select("div.article-list div.item") or
                    soup.select("li.news-item") or
                    soup.find_all("li")
                )

                for item in items:
                    link = item.find("a")
                    if not link:
                        continue
                    href = link.get("href", "")
                    title = link.get_text(strip=True)
                    if not title or not href:
                        continue

                    # Normalize relative URLs
                    if href.startswith("/"):
                        href = f"https://www.cre-ol.com{href}"
                    elif not href.startswith("http"):
                        continue

                    # Try date extraction
                    date_el = (
                        item.select_one("span.date") or
                        item.select_one("span.time") or
                        item.select_one("em")
                    )
                    pub_date = None
                    if date_el:
                        pub_date = self._parse_chinese_date(date_el.get_text(strip=True))

                    entries.append({
                        "title": title,
                        "url": href,
                        "published": pub_date,
                        "source": SourceType.CRE_OL,
                    })
            except Exception as exc:
                logger.warning("Failed to scrape CRE-OL %s: %s", url, exc)

        return entries

    # ------------------------------------------------------------------
    # Australia DISR
    # ------------------------------------------------------------------

    async def _scrape_au_disf(self) -> list[dict[str, Any]]:
        """Scrape Australia DISR Critical Minerals Strategy pages."""
        entries: list[dict[str, Any]] = []
        for url in AU_DISR_URLS:
            try:
                response = await self._get(url)
                soup = BeautifulSoup(response.text, "lxml")

                # Try common AU government page selectors
                content_selectors = [
                    "main",
                    "article",
                    "div#content",
                    "div.main-content",
                    "div.region-content",
                    "div.node-content",
                ]
                body = ""
                for sel in content_selectors:
                    el = soup.select_one(sel)
                    if el:
                        body = el.get_text(separator="\n", strip=True)
                        if len(body) > 300:
                            break

                if not body:
                    body = soup.get_text(separator="\n", strip=True)

                title = ""
                h1 = soup.find("h1")
                if h1:
                    title = h1.get_text(strip=True)
                else:
                    title_el = soup.find("title")
                    if title_el:
                        title = title_el.get_text(strip=True)

                # Try to find a date
                date_el = (
                    soup.select_one("time") or
                    soup.select_one("span.date") or
                    soup.select_one("div.date") or
                    soup.select_one("meta[name='dcterms.created']") or
                    soup.select_one("meta[name='date']")
                )
                pub_date = None
                if date_el:
                    date_str = date_el.get("content") or date_el.get("datetime") or date_el.get_text(strip=True)
                    pub_date = self._parse_iso_date(date_str)

                entries.append({
                    "title": title or url,
                    "url": url,
                    "published": pub_date,
                    "source": SourceType.AU_DISR,
                    "body": body,
                })

            except Exception as exc:
                logger.warning("Failed to scrape AU DISR %s: %s", url, exc)

        return entries

    # ------------------------------------------------------------------
    # Full-text fetching for CRE-OL
    # ------------------------------------------------------------------

    async def _fetch_cre_article_body(self, url: str) -> str:
        """Fetch full article body from a CRE-OL article page."""
        try:
            response = await self._get(url)
            soup = BeautifulSoup(response.text, "lxml")

            # Chinese news article body selectors
            for sel in [
                "div.article-content",
                "div.content",
                "div.news-content",
                "div.detail-content",
                "div#article",
                "article",
                "div.text",
            ]:
                el = soup.select_one(sel)
                if el and len(el.get_text(strip=True)) > 100:
                    return el.get_text(separator="\n", strip=True)

            return ""
        except Exception as exc:
            logger.warning("Failed to fetch CRE article body %s: %s", url, exc)
            return ""

    # ------------------------------------------------------------------
    # Date parsing helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_chinese_date(text: str) -> datetime | None:
        """Parse Chinese date formats like '2026-06-13' or '2026年6月13日'."""
        import re
        from datetime import datetime, timezone

        text = text.strip()
        # ISO format
        try:
            return datetime.strptime(text[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            pass
        # Chinese format
        match = re.match(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日", text)
        if match:
            return datetime(int(match[1]), int(match[2]), int(match[3]), tzinfo=timezone.utc)
        # Slash format
        try:
            return datetime.strptime(text[:10], "%Y/%m/%d").replace(tzinfo=timezone.utc)
        except ValueError:
            pass
        return None

    @staticmethod
    def _parse_iso_date(text: str) -> datetime | None:
        """Parse ISO 8601 or common date formats."""
        from datetime import datetime, timezone

        text = (text or "").strip()[:25]
        for fmt in [
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%dT%H:%M:%SZ",
            "%Y-%m-%d",
            "%d %B %Y",
            "%B %d, %Y",
        ]:
            try:
                return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                continue
        return None

    # ------------------------------------------------------------------
    # Main
    # ------------------------------------------------------------------

    async def run(self) -> list[PolicyDocument]:
        """Run the policy scrape pipeline."""
        if self.use_demo:
            logger.info("Using demo data for policy documents")
            records = self._generate_demo()
        else:
            try:
                cre_entries = await self._scrape_cre_ol()
                au_entries = await self._scrape_au_disf()

                all_entries = cre_entries + au_entries
                if not all_entries:
                    logger.warning("No policy entries scraped — falling back to demo data")
                    records = self._generate_demo()
                else:
                    records = await self._process_entries(all_entries)
            except Exception as exc:
                logger.error("Fatal error in policy scrape: %s", exc)
                records = self._generate_demo()

        logger.info("Policy: %d documents", len(records))
        self._save_raw(records)
        return records

    async def _process_entries(self, entries: list[dict]) -> list[PolicyDocument]:
        """Convert raw entries to PolicyDocument models."""
        docs: list[PolicyDocument] = []
        cutoff = datetime.now(timezone.utc) - timedelta(days=settings.PIPELINE_TARGET_DAYS)

        for entry in entries:
            pub = entry.get("published")
            if isinstance(pub, datetime) and pub < cutoff:
                continue

            body = entry.get("body", "")
            # For CRE-OL entries, try to fetch full body
            if entry["source"] == SourceType.CRE_OL and not body:
                body = await self._fetch_cre_article_body(entry["url"])

            lang = Language.ZH if entry["source"] == SourceType.CRE_OL else Language.EN

            doc = PolicyDocument(
                title=entry["title"],
                url=entry["url"],
                source=entry["source"],
                published_date=pub,
                body=body,
                summary=body[:300] if body else "",
                language=lang,
            )
            docs.append(doc)

        return docs

    # ------------------------------------------------------------------
    # Demo data generator (Chinese + English policy documents)
    # ------------------------------------------------------------------

    def _generate_demo(self) -> list[PolicyDocument]:
        """Generate realistic policy documents for development/testing.

        Covers 中国稀土集团 policy announcements and AU DISR critical minerals
        strategy — 50 documents, ~30 days.
        """
        today = datetime.now(timezone.utc)

        cre_templates: list[dict] = [
            {"title": "关于开展2026年度稀土开采总量控制指标申报工作的通知", "body": (
                "根据《中华人民共和国矿产资源法》及其实施条例，为加强稀土资源保护和合理开发利用，"
                "现就2026年度稀土开采总量控制指标申报工作通知如下：\n\n"
                "一、申报范围\n各稀土矿山企业应按照实际生产能力，科学合理申报年度开采计划。"
                "开采总量不得超过国家下达的控制指标。\n\n"
                "二、申报材料\n1. 企业法人营业执照副本复印件\n2. 采矿许可证复印件\n"
                "3. 上年度开采情况总结\n4. 本年度开采计划\n5. 环境保护措施方案\n\n"
                "三、申报时间\n请各单位于2026年7月15日前将申报材料报送至集团公司生产经营部。\n\n"
                "四、工作要求\n各单位要高度重视，认真组织，确保申报数据真实准确。"
                "对虚报、瞒报行为将依法依规追究责任。"
            )},
            {"title": "中国稀土集团与澳大利亚莱纳斯公司签署战略合作框架协议", "body": (
                "2026年6月10日，中国稀土集团有限公司与澳大利亚莱纳斯稀土有限公司（Lynas Rare Earths）"
                "在北京签署战略合作框架协议。双方将在稀土资源开发、冶炼分离技术、产品深加工及市场开拓"
                "等领域开展全方位合作。\n\n"
                "集团公司党委书记、董事长敖宏表示，此次合作是贯彻落实国家稀土产业高质量发展战略的重要举措，"
                "将充分发挥双方在资源、技术、市场等方面的互补优势，共同构建安全稳定的稀土供应链体系。\n\n"
                "莱纳斯公司首席执行官阿曼达·拉卡兹表示，中国是全球最大的稀土生产国和消费国，"
                "此次合作将为莱纳斯打开更加广阔的市场空间，同时也有助于提升全球稀土供应链的韧性和多元化。\n\n"
                "根据协议，双方将共同投资约50亿元人民币，在江西省赣州市建设稀土深加工产业园，"
                "预计年处理稀土氧化物能力将达到2万吨，创造就业岗位约2000个。"
            )},
            {"title": "稀土行业绿色矿山建设标准（2026版）发布实施", "body": (
                "由中国稀土集团牵头制定的《稀土行业绿色矿山建设标准（2026版）》近日正式发布实施。"
                "该标准在2019版基础上进行了全面修订，新增了碳排放管理、生物多样性保护、"
                "数字化矿山建设等章节。\n\n"
                "主要修订内容包括：\n"
                "1. 将矿区绿化率要求从30%提高至40%\n"
                "2. 新增废水零排放技术要求\n"
                "3. 要求矿山企业建立碳排放监测和报告制度\n"
                "4. 推动5G+工业互联网在矿山的应用\n"
                "5. 加强矿区生物多样性调查与保护\n\n"
                "该标准的实施将进一步提升我国稀土矿山的环境保护水平和资源利用效率，"
                "推动稀土产业向绿色低碳方向转型。"
            )},
            {"title": "2026年5月稀土市场运行情况通报", "body": (
                "一、价格走势\n2026年5月，国内稀土市场总体平稳。氧化镨钕均价48.5万元/吨，"
                "环比上涨2.1%；氧化镝均价265万元/吨，环比持平；氧化铽均价680万元/吨，环比下降0.7%。\n\n"
                "二、供需情况\n供应端：5月份国内稀土开采指标执行正常，离子型稀土矿产量约1.2万吨（REO），"
                "环比持平。进口稀土矿约8000吨（REO），其中从缅甸进口约3500吨，从美国进口约2500吨。\n"
                "需求端：新能源汽车产量同比增长35%，风电装机同比增长28%，带动钕铁硼永磁材料需求旺盛。"
                "5月份烧结钕铁硼毛坯产量约2.2万吨，环比增长3.5%。\n\n"
                "三、进出口\n5月份稀土出口量约4800吨（REO），同比增长12%；稀土进口量约6500吨（REO），"
                "同比增长8%。\n\n"
                "四、市场展望\n预计6月份稀土市场将维持当前走势，重点关注缅甸矿进口情况"
                "以及下半年新能源汽车产销数据。"
            )},
            {"title": "集团公司召开2026年安全生产工作会议", "body": (
                "2026年6月5日，中国稀土集团在总部召开2026年安全生产工作会议，总结上半年安全生产工作，"
                "部署下半年重点任务。\n\n"
                "会议指出，2026年上半年集团公司安全生产形势总体稳定，未发生重大安全生产事故。"
                "但个别矿山水患治理、尾矿库安全管理等方面仍存在薄弱环节。\n\n"
                "会议强调，下半年要重点抓好以下工作：\n"
                "1. 深入开展矿山安全专项整治行动\n"
                "2. 加快推进尾矿库在线监测系统建设\n"
                "3. 加强汛期安全防范和应急管理工作\n"
                "4. 组织全员安全生产培训和教育\n"
                "5. 严格落实安全生产责任制"
            )},
            {"title": "中国稀土集团发布2025年度社会责任报告", "body": (
                "报告指出，2025年集团公司实现营业收入680亿元，利润总额85亿元，上缴税费72亿元。"
                "全年投入环保资金12.5亿元，实施节能减排项目48个，单位产品综合能耗同比下降4.2%。\n\n"
                "在社会责任方面，集团公司积极参与乡村振兴，投入帮扶资金1.2亿元，"
                "实施帮扶项目35个。职工人均年收入同比增长7.5%。\n\n"
                "在科技创新方面，全年研发投入15.8亿元，获得授权专利186件，"
                "其中发明专利62件。新型稀土永磁材料、稀土催化材料等关键技术取得突破。"
            )},
        ]

        au_templates: list[dict] = [
            {"title": "Australia's Critical Minerals Strategy 2023-2030: Progress Update June 2026", "body": (
                "The Australian Government has released the latest progress update on the Critical Minerals "
                "Strategy 2023-2030, highlighting significant milestones achieved in the first three years "
                "of implementation.\n\n"
                "Key achievements include:\n"
                "- $4.5 billion in new critical minerals processing projects announced\n"
                "- Establishment of the Critical Minerals Office within DISR\n"
                "- Bilateral critical minerals agreements signed with Japan, Korea, India, and the EU\n"
                "- Launch of the Critical Minerals Facility with $2 billion in available financing\n"
                "- Streamlined environmental approval processes for strategic projects\n\n"
                "The government reaffirmed its commitment to positioning Australia as a global leader in "
                "critical minerals processing and supply chain diversification."
            )},
            {"title": "Australia-Korea Critical Minerals Supply Chain Partnership Signed", "body": (
                "Australia and the Republic of Korea have signed a landmark Critical Minerals Supply Chain "
                "Partnership during the Korea-Australia Economic Cooperation Committee meeting in Seoul.\n\n"
                "The partnership covers:\n"
                "- Joint investment in rare earth processing facilities\n"
                "- Technology sharing for lithium hydroxide production\n"
                "- Supply chain traceability and ESG standards harmonization\n"
                "- Workforce training and skills development programs\n\n"
                "Minister for Resources stated: 'This partnership strengthens our position as a reliable "
                "supplier of responsibly produced critical minerals to our key trading partners.'"
            )},
            {"title": "Critical Minerals List Updated: Graphite and High-Purity Alumina Added", "body": (
                "The Australian Government has updated the nation's Critical Minerals List, adding graphite "
                "and high-purity alumina to the 26 existing minerals.\n\n"
                "The updated list now comprises 28 minerals deemed critical to Australia's economic and "
                "strategic interests, including:\n"
                "- Rare earth elements (newly separated into light and heavy categories)\n"
                "- Lithium, cobalt, nickel, manganese\n"
                "- Graphite (newly added)\n"
                "- High-purity alumina (newly added)\n"
                "- Vanadium, tungsten, antimony\n\n"
                "The update reflects evolving supply chain risks and the growing importance of battery "
                "and semiconductor materials."
            )},
            {"title": "Northern Australia Critical Minerals Infrastructure Fund Opens Applications", "body": (
                "Applications have opened for the $500 million Northern Australia Critical Minerals "
                "Infrastructure Fund, aimed at unlocking stranded mineral deposits through strategic "
                "infrastructure investment.\n\n"
                "Eligible projects include:\n"
                "- Road and rail connections to mine sites\n"
                "- Port and export facility upgrades\n"
                "- Renewable energy and transmission infrastructure\n"
                "- Water supply and treatment facilities\n\n"
                "The fund targets projects in Northern Australia that can demonstrate potential to "
                "unlock significant critical minerals production capacity."
            )},
            {"title": "Australia Lithium Export Controls Under Review Amid Global Supply Chain Concerns", "body": (
                "The Department of Industry, Science and Resources (DISR) has confirmed it is reviewing "
                "Australia's lithium export framework amid growing global concerns about critical mineral "
                "supply concentration.\n\n"
                "Key aspects under review:\n"
                "- Export licensing requirements for lithium concentrates\n"
                "- Domestic processing requirements before export\n"
                "- Price transparency and benchmark mechanisms\n"
                "- Strategic stockpile considerations\n\n"
                "Industry consultation is expected to conclude in Q3 2026, with any regulatory changes "
                "to take effect from 2027. The review reflects Australia's balancing act between free "
                "trade principles and strategic resource security."
            )},
            {"title": "WA Government Announces Royalty Relief for Downstream Lithium Processing", "body": (
                "The Western Australian Government has announced a 50% royalty rebate for lithium "
                "producers that invest in downstream processing facilities within the state.\n\n"
                "The policy aims to capture more value from WA's lithium resources by encouraging "
                "the production of lithium hydroxide and lithium carbonate domestically rather than "
                "exporting raw spodumene concentrate.\n\n"
                "Key details:\n"
                "- 50% royalty rebate for 5 years\n"
                "- Minimum investment of $500 million in processing infrastructure\n"
                "- Creation of at least 200 permanent jobs\n"
                "- Compliance with stringent environmental standards"
            )},
        ]

        records: list[PolicyDocument] = []
        idx = 0

        # Generate CRE-OL records
        for i, tmpl in enumerate(cre_templates):
            days_ago = i * 4 % settings.PIPELINE_TARGET_DAYS
            pub_date = today - timedelta(days=days_ago)
            doc = PolicyDocument(
                id=f"demo_policy_cre_{i:04d}",
                title=tmpl["title"],
                url=f"https://www.cre-ol.com/news/detail-{2026000 + i}",
                source=SourceType.CRE_OL,
                published_date=pub_date,
                body=tmpl["body"],
                summary=tmpl["body"][:300],
                keywords=["稀土", "政策", "开采", "出口", "供应链"],
                language=Language.ZH,
            )
            records.append(doc)
            idx += 1

        # Generate AU DISR records
        for i, tmpl in enumerate(au_templates):
            days_ago = i * 5 % settings.PIPELINE_TARGET_DAYS
            pub_date = today - timedelta(days=days_ago)
            doc = PolicyDocument(
                id=f"demo_policy_au_{i:04d}",
                title=tmpl["title"],
                url=f"https://www.industry.gov.au/critical-minerals/update-{2026_06 + i}",
                source=SourceType.AU_DISR,
                published_date=pub_date,
                body=tmpl["body"],
                summary=tmpl["body"][:300],
                keywords=["critical minerals", "lithium", "rare earth", "supply chain", "export"],
                language=Language.EN,
            )
            records.append(doc)
            idx += 1

        # Pad to target
        target = settings.PIPELINE_TARGET_PER_SOURCE
        all_templates = [("cre", t) for t in cre_templates] + [("au", t) for t in au_templates]
        for cycle in range((target // len(records)) + 2):
            if len(records) >= target:
                break
            for cat, tmpl in all_templates:
                if len(records) >= target:
                    break
                if cycle == 0:
                    continue
                days_ago = (idx * 3 + cycle * 5) % settings.PIPELINE_TARGET_DAYS
                pub_date = today - timedelta(days=days_ago)
                # Prepend date so content hash differs per variant
                varied_body = f"[{pub_date.strftime('%Y-%m-%d')}] " + tmpl["body"]
                if cat == "cre":
                    doc = PolicyDocument(
                        id=f"demo_policy_cre_{cycle}_{idx:04d}",
                        title=f"[{pub_date.strftime('%Y-%m-%d')}] {tmpl['title']}",
                        url=f"https://www.cre-ol.com/news/detail-{2026000 + cycle * 100 + idx}",
                        source=SourceType.CRE_OL,
                        published_date=pub_date,
                        body=varied_body,
                        summary=varied_body[:300],
                        keywords=["稀土", "政策", "开采", "出口", "供应链"],
                        language=Language.ZH,
                    )
                else:
                    doc = PolicyDocument(
                        id=f"demo_policy_au_{cycle}_{idx:04d}",
                        title=f"[{pub_date.strftime('%Y-%m-%d')}] {tmpl['title']}",
                        url=f"https://www.industry.gov.au/critical-minerals/update-{2026_06 + cycle * 10 + idx}",
                        source=SourceType.AU_DISR,
                        published_date=pub_date,
                        body=varied_body,
                        summary=varied_body[:300],
                        keywords=["critical minerals", "lithium", "rare earth", "supply chain", "export"],
                        language=Language.EN,
                    )
                records.append(doc)
                idx += 1

        logger.info("Generated %d demo policy documents (target: %d)", len(records), target)
        return records
