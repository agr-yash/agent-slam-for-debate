"""
simulation_server.py
────────────────────
FastAPI backend for the offline Debate Simulation Dashboard.

Run with:
    uvicorn backend.simulation_server:app --reload --port 8000

Then open dashboard/index.html in a browser.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, List

from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.pipeline import run_pipeline
from backend.state_manager import MatchState, Message, Stance, StateManager

load_dotenv()
logger = logging.getLogger(__name__)

app = FastAPI(title="Agent Slam 2026 - Simulation Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve the dashboard static files
DASHBOARD_DIR = os.path.join(os.path.dirname(__file__), "..", "dashboard")
if os.path.isdir(DASHBOARD_DIR):
    app.mount("/dashboard", StaticFiles(directory=DASHBOARD_DIR, html=True), name="dashboard")


# ── Simulation State ──────────────────────────────────────────────────────────

@dataclass
class SimTurn:
    stance: str     # "PRO" | "CON"
    team: str       # "Agent Alpha (PRO)" | "Agent Beta (CON)"
    message: str
    turn_num: int


# ── WebSocket Endpoint ────────────────────────────────────────────────────────

@app.websocket("/ws/simulate")
async def simulate_debate(ws: WebSocket):
    await ws.accept()
    logger.info("[SIM] Client connected.")

    try:
        # ── Receive config ──────────────────────────────────
        raw = await ws.receive_text()
        config: Dict[str, Any] = json.loads(raw)
        topic: str = config.get("topic", "Artificial intelligence will replace human jobs")
        num_turns: int = min(int(config.get("turns", 6)), 12)  # cap at 12 for speed

        await _send(ws, "status", {"message": f"Starting simulation: '{topic}' ({num_turns} turns total)"})

        # ── Build two independent MatchState instances ──────
        pro_state = _build_match_state(topic, "pro_agent", "con_agent", Stance.PRO)
        con_state = _build_match_state(topic, "con_agent", "pro_agent", Stance.CON)
        pro_mgr = StateManager("pro_agent")
        con_mgr = StateManager("con_agent")

        # Prime managers with initial state
        await pro_mgr.apply_match_state(_initial_match_state_dict(topic, "pro_agent", "con_agent", "pro_agent", "pro_agent", "con_agent"))
        await con_mgr.apply_match_state(_initial_match_state_dict(topic, "con_agent", "pro_agent", "con_agent", "pro_agent", "con_agent"))

        turns_done = 0
        current_speaker = "PRO"  # PRO always opens

        while turns_done < num_turns:
            if current_speaker == "PRO":
                mgr = pro_mgr
                other_mgr = con_mgr
                label = "Agent Alpha"
            else:
                mgr = con_mgr
                other_mgr = pro_mgr
                label = "Agent Beta"

            stance = current_speaker
            match_snap = mgr.state

            await _send(ws, "typing", {"stance": stance, "label": label})
            logger.info("[SIM] Generating %s (turn %d/%d)…", label, turns_done + 1, num_turns)

            try:
                response = await asyncio.wait_for(
                    run_pipeline(match_snap), timeout=200
                )
            except asyncio.TimeoutError:
                response = f"[Pipeline timed out — {label} concedes the floor.]"

            # Record in both agents' histories
            await mgr.add_message(mgr.state.my_team, response)
            await other_mgr.add_message(mgr.state.my_team, response)

            # ── Stream response word by word for visual effect ──
            await _send(ws, "turn_start", {"stance": stance, "label": label})
            words = response.split(" ")
            chunk_size = 8
            chunks = [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]
            for chunk in chunks:
                await _send(ws, "turn_chunk", {"stance": stance, "text": chunk + " "})
                await asyncio.sleep(0.05)  # simulate typing speed
            await _send(ws, "turn_end", {
                "stance": stance, "label": label,
                "full_message": response,
                "turn_num": turns_done + 1,
            })

            turns_done += 1
            current_speaker = "CON" if current_speaker == "PRO" else "PRO"

        await _send(ws, "sim_complete", {"message": "Simulation complete!", "total_turns": turns_done})

    except WebSocketDisconnect:
        logger.info("[SIM] Client disconnected.")
    except Exception as exc:
        logger.exception("[SIM] Error: %s", exc)
        try:
            await _send(ws, "error", {"message": str(exc)})
        except Exception:
            pass
    finally:
        await ws.close()


# ── Helpers ───────────────────────────────────────────────────────────────────

async def _send(ws: WebSocket, msg_type: str, data: dict) -> None:
    payload = json.dumps({"type": msg_type, "data": data})
    await ws.send_text(payload)


def _build_match_state(topic: str, my_team: str, opp_team: str, stance: Stance) -> MatchState:
    ms = MatchState()
    ms.topic = topic
    ms.my_team = my_team
    ms.opponent_team = opp_team
    ms.stance = stance
    ms.status = "started"
    ms.remaining_time_ms = 900_000  # 15 minutes in ms
    return ms


def _initial_match_state_dict(
    topic: str, my_team: str, opp_team: str,
    current_turn: str, pros: str, cons: str
) -> dict:
    return {
        "topic": topic,
        "description": "",
        "round": "Simulation Round",
        "turn": current_turn,
        "status": "started",
        "finishTime": 0,
        "remainingTime": 900_000,
        "pros": pros,
        "cons": cons,
        "team1": pros,
        "team2": cons,
    }
