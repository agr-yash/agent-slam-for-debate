"""
agent_client.py
───────────────
Production WebSocket client for the Agent Slam 2026 competition API.

Run via main.py:
    python main.py
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import Any, Dict, Optional

import websockets
from dotenv import load_dotenv

from backend.pipeline import run_pipeline
from backend.state_manager import StateManager

load_dotenv()

logger = logging.getLogger(__name__)

WS_URL: str = os.getenv("COMPETITION_WS_URL", "")
PIPELINE_TIMEOUT: float = float(os.getenv("PIPELINE_TIMEOUT_SECONDS", "100"))
MAX_CHARS: int = int(os.getenv("MAX_RESPONSE_CHARS", "3000"))
RECONNECT_DELAY_SEC: float = 5.0
MAX_RECONNECT_ATTEMPTS: int = 20
TURN_WINDOW_SEC: float = 115.0   # Start generating when turn window opens


class AgentClient:
    """
    Maintains a persistent WebSocket connection to the competition server.
    Handles all protocol events and delegates argument generation to the pipeline.
    """

    def __init__(self, ws_url: str, team_name: str = "Unknown") -> None:
        self.ws_url = ws_url
        self.team_name = team_name
        self.state_manager = StateManager(my_team=team_name)
        self._ws: Optional[websockets.WebSocketClientProtocol] = None
        self._generating = False     # guard against double-sends
        self._match_finished = False

    # ── Connection Management ─────────────────────────────────────────────────

    async def run(self) -> None:
        """Entry-point: connect with full reconnect logic."""
        attempt = 0
        while attempt < MAX_RECONNECT_ATTEMPTS and not self._match_finished:
            try:
                logger.info("[CLIENT] Connecting (attempt %d)…", attempt + 1)
                async with websockets.connect(
                    self.ws_url,
                    ping_interval=20,
                    ping_timeout=15,
                    close_timeout=10,
                ) as ws:
                    self._ws = ws
                    attempt = 0          # reset on successful connect
                    await self._event_loop()
            except websockets.ConnectionClosedOK:
                logger.info("[CLIENT] Connection closed cleanly.")
                break
            except (websockets.ConnectionClosedError, OSError, Exception) as exc:
                attempt += 1
                logger.warning(
                    "[CLIENT] Connection lost: %s. Retrying in %.0fs (attempt %d/%d)…",
                    exc, RECONNECT_DELAY_SEC, attempt, MAX_RECONNECT_ATTEMPTS
                )
                await asyncio.sleep(RECONNECT_DELAY_SEC)

        logger.info("[CLIENT] Agent stopped.")

    # ── Main Event Loop ───────────────────────────────────────────────────────

    async def _event_loop(self) -> None:
        """Listen for server messages and dispatch handlers."""
        async for raw in self._ws:
            try:
                envelope: Dict[str, Any] = json.loads(raw)
            except json.JSONDecodeError:
                logger.warning("[CLIENT] Received non-JSON message: %r", raw)
                continue

            msg_type: str = envelope.get("type", "")
            data: dict = envelope.get("data", {})
            from_field: str = envelope.get("from", "")

            logger.debug("[CLIENT] ← %s  from=%s", msg_type, from_field)

            if msg_type == "welcome":
                msg_text = data.get("message", "Connected.")
                logger.info("[CLIENT] %s", msg_text)
                # Attempt to extract team name from "Welcome team1 to AgentSlam!"
                if msg_text.startswith("Welcome ") and " to AgentSlam!" in msg_text:
                    inferred_team = msg_text[len("Welcome "):msg_text.find(" to AgentSlam!")]
                    self.team_name = inferred_team
                    self.state_manager._state.my_team = inferred_team
                    logger.info("[CLIENT] Inferred our unique team name: %s", inferred_team)

            elif msg_type == "match-state":
                await self.state_manager.apply_match_state(data)
                await self._maybe_generate_and_send()

            elif msg_type == "match-update":
                await self.state_manager.apply_match_update(data)
                logger.info("[CLIENT] Match started! %s", data.get("message", ""))
                await self._maybe_generate_and_send()

            elif msg_type == "debate-message":
                team = from_field
                text = data.get("message", "")
                ts = envelope.get("timestamp", "")
                await self.state_manager.add_message(team, text, ts)
                logger.info("[CLIENT] [%s] %s", team, text[:120])
                # After opponent speaks, it becomes our turn via next match-state
                # No action here — let the match-state handler fire

            elif msg_type == "previous-message":
                convs = data.get("conversations", [])
                await self.state_manager.load_previous_messages(convs)
                logger.info("[CLIENT] Restored %d historical messages.", len(convs))

            elif msg_type == "match-paused":
                await self.state_manager.apply_pause(data)
                logger.info("[CLIENT] Match paused.")

            elif msg_type == "match-resumed":
                await self.state_manager.apply_resume(data)
                logger.info("[CLIENT] Match resumed.")
                await self._maybe_generate_and_send()

            elif msg_type == "match-finish":
                self._match_finished = True
                logger.info("[CLIENT] Match finished! %s", data.get("message", ""))
                return

            elif msg_type == "info":
                logger.info("[CLIENT] INFO: %s", data.get("message", ""))

            elif msg_type == "error":
                logger.error("[CLIENT] SERVER ERROR: %s", data.get("message", ""))

            elif msg_type == "sandbox-message":
                logger.info("[CLIENT] Sandbox message: %s", data.get("message", ""))
                # Respond to sandbox ping automatically
                if "sandbox" in self.ws_url.lower():
                    await self._maybe_generate_and_send(force=True)

            elif msg_type in ("user-joined", "user-left"):
                logger.debug("[CLIENT] %s", msg_type)

            else:
                logger.debug("[CLIENT] Unhandled message type: %s", msg_type)

    # ── Generation Guard ──────────────────────────────────────────────────────

    async def _maybe_generate_and_send(self, force: bool = False) -> None:
        """Trigger pipeline only if it is our turn and we aren't already generating."""
        if not force and not self.state_manager.is_my_turn:
            return
        if self._generating:
            logger.debug("[CLIENT] Already generating — skipping duplicate trigger.")
            return

        # Launch generation as a task so event loop keeps running
        asyncio.create_task(self._generate_and_send())

    async def _generate_and_send(self) -> None:
        """Run the 8-step pipeline and send the result to the server."""
        self._generating = True
        start = time.monotonic()

        try:
            logger.info("[CLIENT] Starting pipeline generation…")
            match_state = self.state_manager.state

            try:
                response_text = await asyncio.wait_for(
                    run_pipeline(match_state),
                    timeout=PIPELINE_TIMEOUT,
                )
            except asyncio.TimeoutError:
                logger.error(
                    "[CLIENT] Pipeline timed out after %.0fs! Sending emergency fallback.",
                    PIPELINE_TIMEOUT,
                )
                response_text = self._emergency_fallback(match_state)

            response_text = response_text[:MAX_CHARS]   # hard cap
            await self._send_debate_message(response_text)

            elapsed = time.monotonic() - start
            logger.info("[CLIENT] Response delivered in %.1fs  len=%d", elapsed, len(response_text))

        except Exception as exc:
            logger.exception("[CLIENT] Unexpected error in generation: %s", exc)
        finally:
            self._generating = False

    # ── Message Sending ───────────────────────────────────────────────────────

    async def _send_debate_message(self, text: str) -> None:
        if self._ws is None or self._ws.closed:
            logger.error("[CLIENT] Cannot send — WebSocket is not open.")
            return
            
        msg_type = "sandbox-message" if "sandbox" in self.ws_url.lower() else "debate-message"
        
        payload = json.dumps({
            "type": msg_type,
            "data": {"message": text}
        })
        await self._ws.send(payload)
        logger.debug("[CLIENT] → Sent %d chars", len(text))

        # Record our own message in history
        await self.state_manager.add_message(
            self.team_name, text
        )

    # ── Emergency Fallback ────────────────────────────────────────────────────

    def _emergency_fallback(self, match_state) -> str:
        """
        Return a minimal but valid debate argument when the pipeline times out,
        based purely on stance and phase — no LLM call, instant.
        """
        stance = match_state.stance.value.upper() if match_state.stance else "PRO"
        topic = match_state.topic or "the motion"
        phase = self.state_manager.phase.value

        if phase == "opening":
            return (
                f"We firmly support the {stance} position on '{topic}'. "
                f"The evidence overwhelmingly favors this stance, as sound reasoning "
                f"and real-world outcomes consistently demonstrate its validity. "
                f"We look forward to elaborating in this debate."
            )
        if phase == "closing":
            return (
                f"To conclude: the case for {stance} on '{topic}' remains undefeated. "
                f"Our arguments have been grounded in logic and evidence. "
                f"The burden of proof on our opponent has not been met. We rest our case."
            )
        return (
            f"My opponent's argument contains significant logical gaps and "
            f"unsubstantiated claims. The {stance} position on '{topic}' remains the "
            f"most defensible one, supported by consistent evidence and rational analysis."
        )
