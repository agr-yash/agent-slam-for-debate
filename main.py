"""
main.py
───────
Entry point for the competition agent.

Usage:
    python main.py
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)

logger = logging.getLogger(__name__)


async def main() -> None:
    from backend.agent_client import AgentClient

    ws_url = os.getenv("COMPETITION_WS_URL", "")
    team_name = os.getenv("AGENT_EMAIL", "")

    if not ws_url:
        logger.error("COMPETITION_WS_URL is not set in .env — cannot connect.")
        sys.exit(1)
    if not team_name:
        logger.error("AGENT_EMAIL is not set in .env — cannot identify team.")
        sys.exit(1)

    logger.info("=== Agent Slam 2026 — Agent Starting ===")
    logger.info("Team: %s", team_name)
    logger.info("Server: %s", ws_url)

    client = AgentClient(ws_url=ws_url, team_name=team_name)
    await client.run()

    logger.info("=== Agent exited. ===")


if __name__ == "__main__":
    asyncio.run(main())
