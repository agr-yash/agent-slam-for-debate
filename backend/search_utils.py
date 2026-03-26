"""
search_utils.py
───────────────
Tavily web-search helper with random API-key rotation.

Usage:
    from backend.search_utils import search_topic
    results = await search_topic("Universal Basic Income pros and cons")
"""

from __future__ import annotations

import logging
import os
import random
from typing import List

from dotenv import load_dotenv
from tavily import AsyncTavilyClient

load_dotenv()

logger = logging.getLogger(__name__)

# ── Key pool ─────────────────────────────────────────────────────────────────
_RAW_KEYS: str = os.getenv("TAVILY_API_KEYS", "")
_KEY_POOL: List[str] = [k.strip() for k in _RAW_KEYS.split(",") if k.strip()]

if not _KEY_POOL:
    logger.warning(
        "TAVILY_API_KEYS is empty. Web-search will be disabled. "
        "Set the env variable with comma-separated keys."
    )


def _pick_client() -> AsyncTavilyClient | None:
    """Return an AsyncTavilyClient initialised with a random key, or None."""
    if not _KEY_POOL:
        return None
    key = random.choice(_KEY_POOL)
    logger.debug("Tavily key selected (last 4): ...%s", key[-4:])
    return AsyncTavilyClient(api_key=key)


# ── Public interface ──────────────────────────────────────────────────────────

async def search_topic(query: str, max_results: int | None = None) -> str:
    """
    Search Tavily for `query` and return a formatted context string suitable
    for injection into an LLM prompt.

    Returns an empty string when no keys are configured or a network error
    occurs so the pipeline can continue gracefully.
    """
    max_results = max_results or int(os.getenv("TAVILY_MAX_RESULTS", "3"))
    client = _pick_client()
    if client is None:
        return ""

    try:
        response = await client.search(
            query=query,
            search_depth="advanced",
            max_results=max_results,
            include_answer=True,
        )
        return _format_results(response)
    except Exception as exc:
        logger.warning("Tavily search failed for query %r: %s", query, exc)
        return ""


def _format_results(response: dict) -> str:
    """
    Convert Tavily response dict into a compact, LLM-friendly context block.
    Format:
        [1] <title> — <snippet>  (Source: <url>)
        ...
        Quick Answer: <answer>
    """
    lines: List[str] = []

    for i, result in enumerate(response.get("results", []), start=1):
        title = result.get("title", "").strip()
        content = result.get("content", "").strip()
        url = result.get("url", "").strip()
        snippet = content[:300].replace("\n", " ") if content else ""
        lines.append(f"[{i}] {title} — {snippet}  (Source: {url})")

    answer = response.get("answer", "").strip()
    if answer:
        lines.append(f"\nQuick Answer: {answer}")

    return "\n".join(lines)


async def search_dual(topic: str, opponent_arg: str) -> str:
    """
    Run two searches in parallel:
      1. Background research on the topic itself.
      2. Fact-check / counter-research on the opponent's latest argument.

    Returns a merged context block.
    """
    import asyncio

    topic_ctx, counter_ctx = await asyncio.gather(
        search_topic(f"debate evidence facts: {topic}", max_results=3),
        search_topic(f"counter arguments fact-check: {opponent_arg[:200]}", max_results=2),
    )

    parts: List[str] = []
    if topic_ctx:
        parts.append("=== Topic Research ===\n" + topic_ctx)
    if counter_ctx:
        parts.append("=== Counter-Evidence for Opponent's Claim ===\n" + counter_ctx)

    return "\n\n".join(parts)
