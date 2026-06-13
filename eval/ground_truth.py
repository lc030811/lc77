"""20 ground truth Q&A pairs for evaluating the mining data pipeline.

Each entry has:
  - id: unique identifier
  - query: natural language question (Chinese or English)
  - query_lang: "zh" or "en"
  - relevant_urls: list of URLs that SHOULD be in the top-k results
  - golden_answer: expected answer (for faithfulness evaluation)
  - expected_sources: list of source types that should appear in results
"""

from __future__ import annotations

from typing import TypedDict


class GroundTruthItem(TypedDict):
    id: str
    query: str
    query_lang: str
    relevant_urls: list[str]
    golden_answer: str
    expected_sources: list[str]


GROUND_TRUTH: list[GroundTruthItem] = [
    # ------------------------------------------------------------------
    # Copper price & market queries (English)
    # ------------------------------------------------------------------
    {
        "id": "gt_001",
        "query": "What is the latest LME copper price and how has it trended over the past week?",
        "query_lang": "en",
        "relevant_urls": [
            "https://www.lme.com/en/Metals/Non-ferrous/LME-Copper",
            "https://www.mining.com/news/copper-price-surges-to-3-month-high-on-supply-concerns-0000",
        ],
        "golden_answer": (
            "LME copper prices have been trading around $9,800-9,900/tonne recently, "
            "supported by supply concerns from Chile and strong demand from China's "
            "infrastructure sector. The ICSG projects a 200kt deficit in 2026."
        ),
        "expected_sources": ["lme", "mining_com"],
    },
    {
        "id": "gt_002",
        "query": "How is the copper supply situation in Chile and Peru right now?",
        "query_lang": "en",
        "relevant_urls": [
            "https://www.mining.com/news/chile-copper-output-falls-5-in-may-amid-labor-strikes-0001",
            "https://www.spglobal.com/news/peru-copper-mines-face-community-opposition-over-water-rights-0008",
        ],
        "golden_answer": (
            "Chile's copper output has fallen 5% in May amid labor strikes, "
            "while Peru's copper mines face community opposition over water rights. "
            "These supply disruptions are tightening the global copper market."
        ),
        "expected_sources": ["mining_com", "sp_global"],
    },
    {
        "id": "gt_003",
        "query": "What are the latest zinc price movements and smelter updates in Europe?",
        "query_lang": "en",
        "relevant_urls": [
            "https://www.mining.com/news/zinc-prices-rally-as-european-smelters-struggle-with-energy-costs-0012",
            "https://www.spglobal.com/news/nyrstar-suspends-budel-zinc-smelter-on-high-power-prices-0015",
        ],
        "golden_answer": (
            "Zinc prices have rallied as European smelters struggle with high energy costs. "
            "Nyrstar has suspended its Budel zinc smelter due to power prices. "
            "The zinc market surplus is narrowing as refined output lags demand."
        ),
        "expected_sources": ["mining_com", "sp_global"],
    },
    {
        "id": "gt_004",
        "query": "What is happening with nickel supply from Indonesia?",
        "query_lang": "en",
        "relevant_urls": [
            "https://www.mining.com/news/nickel-prices-under-pressure-as-indonesia-ramps-up-npi-output-0020",
            "https://www.spglobal.com/news/indonesia-nickel-export-ban-debate-intensifies-in-parliament-0021",
        ],
        "golden_answer": (
            "Indonesia continues to ramp up NPI (Nickel Pig Iron) output, putting pressure "
            "on global nickel prices. The Indonesian parliament is debating a potential nickel "
            "export ban. The nickel surplus is expected to persist through 2026."
        ),
        "expected_sources": ["mining_com", "sp_global"],
    },
    {
        "id": "gt_005",
        "query": "What are the latest developments in the lithium market globally?",
        "query_lang": "en",
        "relevant_urls": [
            "https://www.mining.com/news/lithium-prices-stabilize-after-18-month-decline-as-supply-cuts-bite-0028",
            "https://www.mining.com/news/albemarle-announces-further-lithium-production-cuts-in-australia-0029",
        ],
        "golden_answer": (
            "Lithium prices have stabilized after an 18-month decline as supply cuts take effect. "
            "Albemarle has announced further lithium production cuts in Australia. "
            "Direct lithium extraction technology breakthroughs are lowering costs by 30%."
        ),
        "expected_sources": ["mining_com", "sp_global"],
    },
    {
        "id": "gt_006",
        "query": "What is the iron ore price outlook given China's property sector slowdown?",
        "query_lang": "en",
        "relevant_urls": [
            "https://www.mining.com/news/iron-ore-price-drops-below-100-slash-t-on-china-steel-demand-concerns-0038",
            "https://www.mining.com/news/china-property-sector-slowdown-weighs-on-iron-ore-outlook-0040",
        ],
        "golden_answer": (
            "Iron ore prices have dropped below $100/tonne on China steel demand concerns. "
            "The property sector slowdown in China continues to weigh on the iron ore outlook. "
            "China iron ore port stockpiles have built for three consecutive weeks."
        ),
        "expected_sources": ["mining_com", "sp_global", "mysteel"],
    },
    {
        "id": "gt_007",
        "query": "What is the current SHFE lithium carbonate price?",
        "query_lang": "en",
        "relevant_urls": [
            "https://www.shfe.com.cn/en/market/dailymarket/",
        ],
        "golden_answer": (
            "SHFE lithium carbonate futures are trading around 118,000 CNY/tonne, "
            "with daily volatility of approximately 1,500 CNY/tonne."
        ),
        "expected_sources": ["shfe"],
    },
    # ------------------------------------------------------------------
    # Critical minerals policy (Chinese + English)
    # ------------------------------------------------------------------
    {
        "id": "gt_008",
        "query": "近 7 天澳洲锂出口政策有何变化?",
        "query_lang": "zh",
        "relevant_urls": [
            "https://www.industry.gov.au/critical-minerals/update-20266",
        ],
        "golden_answer": (
            "澳大利亚工业科学资源部正在审查锂出口框架，审查内容包括出口许可要求、"
            "国内加工要求、价格透明机制和战略储备考虑。行业咨询预计在2026年Q3结束，"
            "任何监管变化将从2027年起生效。"
        ),
        "expected_sources": ["au_disf"],
    },
    {
        "id": "gt_009",
        "query": "Australia critical minerals processing investment developments 2026",
        "query_lang": "en",
        "relevant_urls": [
            "https://www.industry.gov.au/critical-minerals/update-20266",
        ],
        "golden_answer": (
            "Australia's Critical Minerals Strategy has achieved significant milestones "
            "including $4.5 billion in new processing projects, establishment of the "
            "Critical Minerals Office, bilateral agreements with Japan, Korea, India, and EU, "
            "and $2 billion in available financing through the Critical Minerals Facility."
        ),
        "expected_sources": ["au_disf"],
    },
    {
        "id": "gt_010",
        "query": "中国稀土集团2026年有哪些新的政策措施?",
        "query_lang": "zh",
        "relevant_urls": [
            "https://www.cre-ol.com/news/detail-2026000",
            "https://www.cre-ol.com/news/detail-2026001",
            "https://www.cre-ol.com/news/detail-2026002",
        ],
        "golden_answer": (
            "中国稀土集团2026年发布了稀土开采总量控制指标申报通知，"
            "与澳大利亚莱纳斯公司签署了战略合作框架协议投资50亿元建设稀土深加工产业园，"
            "并发布了《稀土行业绿色矿山建设标准（2026版）》。"
        ),
        "expected_sources": ["cre_ol"],
    },
    {
        "id": "gt_011",
        "query": "What is the updated Australian Critical Minerals List?",
        "query_lang": "en",
        "relevant_urls": [
            "https://www.industry.gov.au/critical-minerals/update-20268",
        ],
        "golden_answer": (
            "Australia has updated its Critical Minerals List to 28 minerals, adding "
            "graphite and high-purity alumina. Rare earth elements have been separated "
            "into light and heavy categories. The update reflects evolving supply chain "
            "risks and growing importance of battery and semiconductor materials."
        ),
        "expected_sources": ["au_disf"],
    },
    {
        "id": "gt_012",
        "query": "稀土市场价格最近有什么变化?",
        "query_lang": "zh",
        "relevant_urls": [
            "https://www.cre-ol.com/news/detail-2026003",
        ],
        "golden_answer": (
            "2026年5月国内稀土市场总体平稳。氧化镨钕均价48.5万元/吨环比上涨2.1%，"
            "氧化镝均价265万元/吨环比持平，氧化铽均价680万元/吨环比下降0.7%。"
            "新能源汽车产量同比增长35%带动钕铁硼永磁材料需求旺盛。"
        ),
        "expected_sources": ["cre_ol"],
    },
    {
        "id": "gt_013",
        "query": "Australia's Northern Territory critical minerals infrastructure funding",
        "query_lang": "en",
        "relevant_urls": [
            "https://www.industry.gov.au/critical-minerals/update-20269",
        ],
        "golden_answer": (
            "Applications have opened for the $500 million Northern Australia Critical "
            "Minerals Infrastructure Fund. Eligible projects include road and rail connections, "
            "port upgrades, renewable energy infrastructure, and water supply facilities."
        ),
        "expected_sources": ["au_disf"],
    },
    {
        "id": "gt_014",
        "query": "中国稀土集团安全生产和环保方面有什么新要求?",
        "query_lang": "zh",
        "relevant_urls": [
            "https://www.cre-ol.com/news/detail-2026004",
            "https://www.cre-ol.com/news/detail-2026005",
        ],
        "golden_answer": (
            "中国稀土集团2026年召开了安全生产工作会议部署下半年重点任务，"
            "包括矿山安全专项整治、尾矿库在线监测系统建设、汛期安全防范等工作。"
            "2025年度全年投入环保资金12.5亿元，单位产品综合能耗同比下降4.2%。"
        ),
        "expected_sources": ["cre_ol"],
    },
    # ------------------------------------------------------------------
    # Cross-source / mixed queries
    # ------------------------------------------------------------------
    {
        "id": "gt_015",
        "query": "How is the global critical minerals race affecting mining investments?",
        "query_lang": "en",
        "relevant_urls": [
            "https://www.mining.com/news/critical-minerals-race-reshapes-global-mining-investment-flows-0046",
            "https://www.spglobal.com/news/critical-mineral-processing-capacity-concentrated-in-china-iea-warns-0055",
        ],
        "golden_answer": (
            "The critical minerals race is reshaping global mining investment flows. "
            "The IEA warns that critical mineral processing capacity is concentrated in China. "
            "The World Bank warns of mineral supply gaps for the clean energy transition. "
            "Mining tax reforms are spreading across Africa as governments seek bigger revenue shares."
        ),
        "expected_sources": ["mining_com", "sp_global"],
    },
    {
        "id": "gt_016",
        "query": "What are the key ESG and sustainability trends in mining for 2026?",
        "query_lang": "en",
        "relevant_urls": [
            "https://www.spglobal.com/news/mining-esg-standards-tighten-as-investors-demand-scope-3-disclosures-0047",
            "https://www.mining.com/news/tailings-dam-safety-standards-updated-5-key-changes-for-operators-0053",
            "https://www.mining.com/news/water-scarcity-emerges-as-top-risk-for-south-american-copper-mines-0054",
        ],
        "golden_answer": (
            "Mining ESG standards are tightening with investors demanding Scope 3 disclosures. "
            "Tailings dam safety standards have been updated with 5 key changes. "
            "Water scarcity is emerging as a top risk for South American copper mines. "
            "Carbon capture pilots are being launched at copper smelters."
        ),
        "expected_sources": ["mining_com", "sp_global"],
    },
    {
        "id": "gt_017",
        "query": "What is the EV battery materials supply and demand outlook?",
        "query_lang": "en",
        "relevant_urls": [
            "https://www.mining.com/news/ev-demand-drives-copper-wire-and-cable-market-to-new-highs-0007",
            "https://www.spglobal.com/news/ev-battery-nickel-demand-forecast-to-grow-25-percent-annually-through-2030-0027",
            "https://www.mining.com/news/lithium-prices-stabilize-after-18-month-decline-as-supply-cuts-bite-0028",
        ],
        "golden_answer": (
            "EV battery materials demand is growing strongly. Nickel demand for EV batteries "
            "is forecast to grow 25% annually through 2030. Copper wire and cable demand is "
            "reaching new highs driven by EVs. Lithium prices have stabilized after an 18-month "
            "decline as supply cuts take effect."
        ),
        "expected_sources": ["mining_com", "sp_global"],
    },
    {
        "id": "gt_018",
        "query": "Compare LME copper, zinc, and nickel price trends over the past month",
        "query_lang": "en",
        "relevant_urls": [
            "https://www.lme.com/en/Metals/Non-ferrous/LME-Copper",
            "https://www.lme.com/en/Metals/Non-ferrous/LME-Zinc",
            "https://www.lme.com/en/Metals/Non-ferrous/LME-Nickel",
        ],
        "golden_answer": (
            "LME copper (~$9,850/t), zinc (~$2,850/t), and nickel (~$17,200/t) prices have "
            "all experienced volatility over the past month. Copper is supported by supply "
            "concerns, zinc by European smelter cuts, and nickel is under pressure from "
            "Indonesian supply growth."
        ),
        "expected_sources": ["lme", "mining_com"],
    },
    {
        "id": "gt_019",
        "query": "澳洲和中国的关键矿产合作有什么最新进展?",
        "query_lang": "zh",
        "relevant_urls": [
            "https://www.cre-ol.com/news/detail-2026001",
            "https://www.industry.gov.au/critical-minerals/update-20267",
        ],
        "golden_answer": (
            "中国稀土集团与澳大利亚莱纳斯公司签署了战略合作框架协议，投资约50亿元人民币"
            "在江西赣州建设稀土深加工产业园。同时澳大利亚与韩国签署了关键矿产供应链合作"
            "伙伴关系，涉及稀土加工设施联合投资。"
        ),
        "expected_sources": ["cre_ol", "au_disf"],
    },
    {
        "id": "gt_020",
        "query": "铁矿石和锂的价格最近一个月怎么走? 有什么影响因素?",
        "query_lang": "zh",
        "relevant_urls": [
            "https://www.mining.com/news/iron-ore-price-drops-below-100-slash-t-on-china-steel-demand-concerns-0038",
            "https://www.mining.com/news/lithium-prices-stabilize-after-18-month-decline-as-supply-cuts-bite-0028",
            "https://www.spglobal.com/news/china-iron-ore-port-stockpiles-build-for-third-consecutive-week-0045",
        ],
        "golden_answer": (
            "铁矿石价格跌破100美元/吨，受中国房地产行业放缓和钢铁需求担忧影响，"
            "港口库存连续三周增加。锂价在经历18个月下跌后企稳，Albemarle等主要生产商"
            "在澳大利亚进一步减产，直接提锂技术突破有望降低成本30%。"
        ),
        "expected_sources": ["mining_com", "sp_global", "mysteel", "shfe"],
    },
]
