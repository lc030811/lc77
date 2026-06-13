"""Evaluation metrics: recall@k, answer faithfulness.

- recall_at_k: measures whether ground-truth relevant URLs appear in the top-k results
- faithfulness_score: LLM judge evaluates whether the answer is supported by retrieved context
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def recall_at_k(
    retrieved_urls: list[str],
    relevant_urls: list[str],
    k: int = 5,
) -> float:
    """Compute recall@k: fraction of relevant URLs found in top-k retrieved results.

    Args:
        retrieved_urls: URLs returned by the search (already truncated to k)
        relevant_urls: ground truth relevant URLs
        k: cutoff rank

    Returns:
        Recall score between 0.0 and 1.0
    """
    if not relevant_urls:
        return 1.0  # no ground truth URLs → perfect by default

    retrieved_set = {_normalize_url(u) for u in retrieved_urls[:k]}
    relevant_set = {_normalize_url(u) for u in relevant_urls}

    found = relevant_set & retrieved_set
    return len(found) / len(relevant_set)


async def faithfulness_score(
    query: str,
    retrieved_contexts: list[str],
    golden_answer: str,
    llm_model: str | None = None,
) -> float:
    """Evaluate answer faithfulness using an LLM judge.

    Scores (1-5) how well the golden answer is supported by the retrieved contexts.
    Only uses an LLM if OPENAI_API_KEY is configured; otherwise returns a heuristic score.

    Args:
        query: the original query
        retrieved_contexts: full text of top-k retrieved results
        golden_answer: expected/golden answer
        llm_model: OpenAI model to use (defaults to gpt-4o-mini)

    Returns:
        Faithfulness score between 1.0 and 5.0
    """
    from config import settings

    if not retrieved_contexts:
        return 1.0

    # Try LLM judge if available
    if settings.OPENAI_API_KEY:
        try:
            return await _llm_faithfulness(
                query, retrieved_contexts, golden_answer, llm_model or settings.EVAL_LLM_MODEL,
            )
        except Exception as exc:
            logger.warning("LLM faithfulness evaluation failed: %s. Using heuristic.", exc)

    # Fallback: heuristic based on keyword overlap
    return _heuristic_faithfulness(query, retrieved_contexts, golden_answer)


async def _llm_faithfulness(
    query: str,
    contexts: list[str],
    golden: str,
    model: str,
) -> float:
    """Use an LLM to judge faithfulness on a 1-5 scale."""
    from openai import AsyncOpenAI

    client = AsyncOpenAI()
    context_text = "\n\n---\n\n".join(ctx[:1500] for ctx in contexts[:5])

    prompt = (
        "You are evaluating a retrieval system for a mining data pipeline. "
        "Given a query, retrieved contexts, and a golden answer, rate how well "
        "the golden answer is SUPPORTED by the retrieved contexts on a 1-5 scale:\n\n"
        "1 = Answer is completely unsupported / contradicted by contexts\n"
        "2 = Answer is mostly unsupported, only minor details match\n"
        "3 = Answer is partially supported, some claims match contexts\n"
        "4 = Answer is well supported, most claims are in the contexts\n"
        "5 = Answer is fully supported, all claims are directly in the contexts\n\n"
        f"QUERY: {query}\n\n"
        f"RETRIEVED CONTEXTS:\n{context_text}\n\n"
        f"GOLDEN ANSWER: {golden}\n\n"
        "Respond with ONLY a single integer (1-5), no other text."
    )

    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=5,
        temperature=0,
    )

    text = response.choices[0].message.content.strip()
    # Extract digit
    import re
    match = re.search(r"[1-5]", text)
    if match:
        return float(match.group())
    return 3.0  # default if parsing fails


def _heuristic_faithfulness(
    query: str,
    contexts: list[str],
    golden: str,
) -> float:
    """Simple keyword-overlap heuristic for faithfulness scoring.

    Counts how many key terms from the golden answer appear in the contexts.
    """
    import re

    # Extract meaningful words from golden answer (English + Chinese)
    golden_words: set[str] = set()
    # English words
    for w in re.findall(r"[a-zA-Z]{3,}", golden.lower()):
        golden_words.add(w)
    # Chinese bigrams
    chinese_chars = re.findall(r"[一-鿿]", golden)
    for i in range(len(chinese_chars) - 1):
        golden_words.add(chinese_chars[i] + chinese_chars[i + 1])

    if not golden_words:
        return 3.0

    context_text = " ".join(contexts).lower()
    matches = sum(1 for w in golden_words if w.lower() in context_text)
    overlap = matches / len(golden_words)

    # Map overlap to 1-5 scale
    if overlap >= 0.8:
        return 5.0
    elif overlap >= 0.6:
        return 4.0
    elif overlap >= 0.4:
        return 3.0
    elif overlap >= 0.2:
        return 2.0
    return 1.0


def _normalize_url(url: str) -> str:
    """Normalize URL for comparison: lowercase, strip trailing slash."""
    return url.strip().lower().rstrip("/")
