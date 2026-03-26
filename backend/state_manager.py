"""
state_manager.py
────────────────
Tracks the complete, persistent state of a live debate match.
Updated after every WebSocket event. Thread-safe via asyncio.Lock.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

logger = logging.getLogger(__name__)


class DebatePhase(str, Enum):
    OPENING = "opening"
    REBUTTAL = "rebuttal"
    CLOSING = "closing"


class Stance(str, Enum):
    PRO = "pro"
    CON = "con"


@dataclass
class Message:
    team: str
    text: str
    timestamp: str = ""


@dataclass
class MatchState:
    """All mutable state for one match."""

    # Identity
    my_team: str = ""
    opponent_team: str = ""
    stance: Optional[Stance] = None

    # Debate content
    topic: str = ""
    description: str = ""
    round_name: str = ""

    # Conversation history (chronological)
    history: List[Message] = field(default_factory=list)

    # Turn control
    current_turn: str = ""      # team name whose turn it is
    turn_number: int = 0        # incremented every time WE speak

    # Timing
    finish_time_ms: int = 0     # Unix ms when match ends
    remaining_time_ms: int = 0

    # Status
    status: str = "pending"     # pending | active | started | paused | completed

    # Extracted intelligence
    opponent_weaknesses: List[str] = field(default_factory=list)
    our_strong_points: List[str] = field(default_factory=list)


class StateManager:
    """Thread-safe wrapper around MatchState for a single match."""

    def __init__(self, my_team: str) -> None:
        self._state = MatchState(my_team=my_team)
        self._lock = asyncio.Lock()

    # ── Getters ──────────────────────────────────────────────────────────────

    @property
    def state(self) -> MatchState:
        """Return a snapshot (not a copy — for read-only use)."""
        return self._state

    @property
    def is_my_turn(self) -> bool:
        return (
            self._state.current_turn == self._state.my_team
            and self._state.status == "started"
        )

    @property
    def phase(self) -> DebatePhase:
        """
        Determine debate phase based on turn number and remaining time.
        Heuristic:
          - turn 0-1           → OPENING
          - remaining_time < 3 min → CLOSING
          - otherwise          → REBUTTAL
        """
        remaining_sec = self._state.remaining_time_ms / 1000

        if self._state.turn_number <= 1:
            return DebatePhase.OPENING
        if remaining_sec > 0 and remaining_sec < 180:
            return DebatePhase.CLOSING
        return DebatePhase.REBUTTAL

    @property
    def opponent_last_message(self) -> str:
        """Return the most recent message from the opponent."""
        for msg in reversed(self._state.history):
            if msg.team == self._state.opponent_team:
                return msg.text
        return ""

    @property
    def conversation_context(self) -> str:
        """Return the last 10 messages as a readable block."""
        msgs = self._state.history[-10:]
        lines = []
        for m in msgs:
            label = "US" if m.team == self._state.my_team else "OPPONENT"
            lines.append(f"[{label}] {m.text}")
        return "\n".join(lines)

    # ── Updaters ─────────────────────────────────────────────────────────────

    async def apply_match_state(self, data: dict) -> None:
        """Apply a `match-state` payload from the server."""
        async with self._lock:
            s = self._state
            s.topic = data.get("topic", s.topic)
            s.description = data.get("description", s.description)
            s.round_name = data.get("round", s.round_name)
            s.current_turn = data.get("turn", s.current_turn)
            s.status = data.get("status", s.status)
            s.finish_time_ms = data.get("finishTime", s.finish_time_ms)
            s.remaining_time_ms = data.get("remainingTime", s.remaining_time_ms)

            # Resolve stance
            pros_team = data.get("pros", "")
            cons_team = data.get("cons", "")
            if pros_team == s.my_team:
                s.stance = Stance.PRO
                s.opponent_team = cons_team
            elif cons_team == s.my_team:
                s.stance = Stance.CON
                s.opponent_team = pros_team

            logger.info(
                "State updated | phase=%s | turn=%s | status=%s | remaining=%.0fs",
                self.phase, s.current_turn, s.status, s.remaining_time_ms / 1000
            )

    async def apply_match_update(self, data: dict) -> None:
        """Apply a `match-update` payload."""
        async with self._lock:
            self._state.finish_time_ms = data.get("finishTime", self._state.finish_time_ms)
            self._state.status = "started"

    async def add_message(self, team: str, text: str, timestamp: str = "") -> None:
        """Append a debate message to history."""
        async with self._lock:
            self._state.history.append(Message(team=team, text=text, timestamp=timestamp))
            if team == self._state.my_team:
                self._state.turn_number += 1

    async def load_previous_messages(self, conversations: list) -> None:
        """Restore conversation history upon rejoining a live match."""
        async with self._lock:
            self._state.history.clear()
            for conv in conversations:
                self._state.history.append(
                    Message(
                        team=conv.get("team", ""),
                        text=conv.get("message", ""),
                        timestamp=conv.get("timestamp", ""),
                    )
                )
            logger.info("Loaded %d previous messages.", len(self._state.history))

    async def record_opponent_weakness(self, weakness: str) -> None:
        async with self._lock:
            if weakness and weakness not in self._state.opponent_weaknesses:
                self._state.opponent_weaknesses.append(weakness)

    async def record_our_strong_point(self, point: str) -> None:
        async with self._lock:
            if point and point not in self._state.our_strong_points:
                self._state.our_strong_points.append(point)

    async def apply_pause(self, data: dict) -> None:
        async with self._lock:
            self._state.status = "paused"
            self._state.remaining_time_ms = data.get("timeRemaining", self._state.remaining_time_ms)

    async def apply_resume(self, data: dict) -> None:
        async with self._lock:
            self._state.status = "started"
            self._state.finish_time_ms = data.get("finishTime", self._state.finish_time_ms)
            self._state.current_turn = self._extract_turn_from_resume(data)

    def _extract_turn_from_resume(self, data: dict) -> str:
        """Parse 'It's teamX's turn.' from a match-resumed message."""
        msg: str = data.get("message", "")
        for team in [self._state.my_team, self._state.opponent_team]:
            if team and team in msg:
                return team
        return self._state.current_turn
