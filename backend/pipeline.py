"""
pipeline.py
───────────
The 8-step Multi-Model Reasoning Pipeline implemented as a LangGraph StateGraph.

Flow:
  research → generate → critique → refine → evaluate → select → optimize → output
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from typing import Annotated, List, TypedDict

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langgraph.graph import END, StateGraph

from backend.search_utils import search_dual
from backend.state_manager import DebatePhase, MatchState, Stance

load_dotenv()

logger = logging.getLogger(__name__)

MODEL_X = os.getenv("MODEL_X", "llama3")
MODEL_Y = os.getenv("MODEL_Y", "mistral")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
MAX_CHARS = int(os.getenv("MAX_RESPONSE_CHARS", "3000"))
# FAST_MODE skips critique+refine (saves ~4 LLM calls / ~40s per turn)
FAST_MODE = os.getenv("FAST_MODE", "false").lower() in ("1", "true", "yes")
# INSTANT_MODE skips parallel generation and optimization entirely (~1 LLM call total)
INSTANT_MODE = os.getenv("INSTANT_MODE", "false").lower() in ("1", "true", "yes")
# Per-call LLM timeout in seconds (prevents one stuck call from killing the pipeline)
LLM_CALL_TIMEOUT = int(os.getenv("LLM_CALL_TIMEOUT", "150"))  # increased to 150s for heavy 9b models


# ── Helper: build ChatOllama ──────────────────────────────────────────────────

def _llm(model: str, temperature: float = 0.7, max_tokens: int = 600) -> ChatOllama:
    return ChatOllama(
        model=model,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
        num_predict=max_tokens,
    )


async def _safe_invoke(llm: "ChatOllama", prompt: str, fallback: str = "") -> str:
    """Invoke an LLM with a per-call timeout. Returns fallback string on timeout/error."""
    try:
        resp = await asyncio.wait_for(llm.ainvoke(prompt), timeout=LLM_CALL_TIMEOUT)
        return resp.content.strip()
    except asyncio.TimeoutError:
        logger.warning("[PIPELINE] LLM call timed out after %ds — using fallback.", LLM_CALL_TIMEOUT)
        return fallback
    except Exception as exc:
        logger.warning("[PIPELINE] LLM call failed: %s — using fallback.", exc)
        return fallback


# ── Graph State ───────────────────────────────────────────────────────────────

class PipelineState(TypedDict):
    # Inputs
    topic: str
    stance: str                 # "PRO" or "CON"
    phase: str                  # "opening" | "rebuttal" | "closing"
    opponent_last: str
    conversation_context: str
    opponent_weaknesses: List[str]
    our_strong_points: List[str]

    # Intermediate
    research_context: str
    rx: str                     # Model X initial response
    ry: str                     # Model Y initial response
    cx: str                     # Critique of Rx (by Y)
    cy: str                     # Critique of Ry (by X)
    fx: str                     # Refined Rx
    fy: str                     # Refined Ry
    scores: List[dict]          # [{text, score, breakdown}]
    winner: str                 # selected best response

    # Output
    final_response: str


# ── STEP 1: Research ─────────────────────────────────────────────────────────

async def node_research(state: PipelineState) -> dict:
    """Fetch live web context via Tavily before any generation."""
    logger.info("[PIPELINE] Step 1: Research")
    ctx = await search_dual(state["topic"], state.get("opponent_last", ""))
    return {"research_context": ctx}


# ── STEP 2: Divergent Generation ─────────────────────────────────────────────

def _generation_prompt(state: PipelineState, style: str) -> str:
    phase_instructions = {
        "opening": (
            "This is the OPENING. Define your stance clearly. "
            "Present 2-3 strong, well-evidenced arguments. Establish authority and credibility."
        ),
        "rebuttal": (
            "This is a REBUTTAL turn. Directly attack the opponent's specific points. "
            "Expose logical flaws, missing evidence, or faulty assumptions. "
            "Then reinforce your own position with fresh arguments."
        ),
        "closing": (
            "This is the CLOSING ARGUMENT. Summarize your top 2 arguments persuasively. "
            "Highlight the opponent's key weaknesses. End with a powerful, memorable conclusion."
        ),
    }

    style_inst = {
        "logical":    "Prioritize sound logical reasoning, cite evidence, use clear structured arguments. Avoid emotional appeals.",
        "persuasive": "Prioritize rhetoric, emotional resonance, vivid language, and narrative. Make it memorable and moving.",
        "aggressive": "Be direct and combative. Aggressively expose every flaw in the opponent's reasoning.",
    }

    weaknesses_block = ""
    if state.get("opponent_weaknesses"):
        weaknesses_block = "Known opponent weaknesses to exploit:\n" + "\n".join(
            f"- {w}" for w in state["opponent_weaknesses"][-5:]
        )

    research_block = ""
    if state.get("research_context"):
        research_block = (
            "\n\nWEB RESEARCH CONTEXT (use this to cite facts; include Source URLs inline):\n"
            + state["research_context"]
        )

    # Add stronger dynamic refutation instruction if the opponent has already spoken
    refutation_rule = ""
    if state.get('opponent_last'):
        refutation_rule = (
            "- CRITICAL DIRECTIVE: You MUST DISAGREE with the opponent's point of view above.\n"
            "- CRITICAL DIRECTIVE: Identify flaws in their argument and argue the OPPOSITE side.\n"
            "- CRITICAL DIRECTIVE: DO NOT agree with the opponent under any circumstances."
        )

    return f"""You are an elite competitive debater.

TOPIC: {state['topic']}
YOUR STANCE: {state['stance']} (You must defend this stance strongly against the opponent)
DEBATE PHASE: {state['phase'].upper()}

{phase_instructions.get(state['phase'], '')}

STYLE DIRECTIVE: {style_inst.get(style, '')}

<conversation_so_far>
{state.get('conversation_context', 'No prior exchanges.')}
</conversation_so_far>

<opponents_argument_to_refute>
{state.get('opponent_last', 'Opponent has not yet spoken.')}
</opponents_argument_to_refute>

{weaknesses_block}
{research_block}

RULES:
- Stay strictly under 3000 characters.
- NEVER fabricate statistics, laws, or studies.
- If you cite a fact from the research above, append (Source: <url>) inline.
- Write ONE coherent argument response. No preamble, no labels.
- CRITICAL: DO NOT take a neutral, balanced, or holistic stance. You must take an EXTREME and POLARIZED stance.
- CRITICAL: DO NOT copy or agree with the opponent. You must actively REFUTE and DISAGREE with their points.
- CRITICAL: You must argue fiercely for the {state['stance']} side of the topic.
- CRITICAL: DO NOT output <think> tags or reasoning steps. Output ONLY your final verbal argument.
{refutation_rule}

YOUR NEW ARGUMENT (Start actively refuting the opponent if they have spoken):
"""


async def node_generate(state: PipelineState) -> dict:
    """Step 2: Parallel divergent generation from Model X and Model Y."""
    logger.info("[PIPELINE] Step 2: Generate (parallel)")

    llm_x = _llm(MODEL_X, temperature=0.65, max_tokens=600)
    llm_y = _llm(MODEL_Y, temperature=0.80, max_tokens=600)

    prompt_logic = _generation_prompt(state, "logical")
    prompt_persuade = _generation_prompt(state, "persuasive")

    if INSTANT_MODE:
        # Generate exactly 1 response sequentially to avoid VRAM parallel thrashing
        logger.info("[PIPELINE] INSTANT_MODE: Generating 1 response only.")
        rx = await _safe_invoke(llm_x, prompt_logic, fallback="[Generation timed out]")
        return {"rx": rx, "ry": "", "winner": rx}

    rx, ry = await asyncio.gather(
        _safe_invoke(llm_x, prompt_logic, fallback="[Generation timed out]"),
        _safe_invoke(llm_y, prompt_persuade, fallback="[Generation timed out]"),
    )
    logger.debug("[PIPELINE] Rx len=%d  Ry len=%d", len(rx), len(ry))
    return {"rx": rx, "ry": ry}


# ── STEP 3: Cross-Critique ────────────────────────────────────────────────────

_CRITIQUE_PROMPT = """\
You are a harsh debate critic. Critique the argument below used in a debate.
TOPIC: {topic}  |  STANCE: {stance}

ARGUMENT TO CRITIQUE:
{argument}

Provide a structured critique covering ALL of the following:
1. Logical weaknesses or fallacies
2. Missing counterarguments the opponent will exploit
3. Weak persuasion points or poor rhetoric
4. Unsupported or potentially hallucinated claims
5. Opportunities to attack more aggressively

Be specific. Output only the critique — no preamble.
"""


async def node_critique(state: PipelineState) -> dict:
    """Step 3: Cross-critique — X critiques Y, Y critiques X (parallel)."""
    logger.info("[PIPELINE] Step 3: Critique (parallel)")

    llm_x = _llm(MODEL_X, temperature=0.3, max_tokens=400)
    llm_y = _llm(MODEL_Y, temperature=0.3, max_tokens=400)

    cx, cy = await asyncio.gather(
        _safe_invoke(llm_y, _CRITIQUE_PROMPT.format(topic=state["topic"], stance=state["stance"], argument=state["rx"]), fallback=""),
        _safe_invoke(llm_x, _CRITIQUE_PROMPT.format(topic=state["topic"], stance=state["stance"], argument=state["ry"]), fallback=""),
    )
    logger.debug("[PIPELINE] Cx len=%d  Cy len=%d", len(cx), len(cy))
    return {"cx": cx, "cy": cy}


# ── STEP 4: Self-Refinement ───────────────────────────────────────────────────

_REFINE_PROMPT = """\
You are an elite debater. You have written an initial argument and received a critique from your opponent's perspective. Your job is to refine your argument.

TOPIC: {topic}
YOUR STANCE: {stance}
PHASE: {phase}

<your_original_argument>
{original}
</your_original_argument>

<critique_received>
{critique}
</critique_received>

<opponents_argument_to_refute>
{opponent_last}
</opponents_argument_to_refute>

WEB RESEARCH (cite facts inline with Source URLs):
{research_context}

Rewrite your argument addressing every critique point. Fix logical gaps, strengthen persuasion, and directly counter the opponent's points. Output ONLY the final improved argument. Stay under 3000 characters. NEVER fabricate facts.
CRITICAL: You must explicitly disagree with the opponent and defend the {stance} side.

YOUR REFINED ARGUMENT:
"""


async def node_refine(state: PipelineState) -> dict:
    """Step 4: Each model refines its own response using received critique."""
    logger.info("[PIPELINE] Step 4: Refine (parallel)")

    llm_x = _llm(MODEL_X, temperature=0.6, max_tokens=600)
    llm_y = _llm(MODEL_Y, temperature=0.7, max_tokens=600)

    fx, fy = await asyncio.gather(
        _safe_invoke(llm_x, _REFINE_PROMPT.format(
            topic=state["topic"], stance=state["stance"], phase=state["phase"],
            original=state["rx"], critique=state["cx"],
            opponent_last=str(state.get("opponent_last", "")),
            research_context=str(state.get("research_context", "")),
        ), fallback=str(state.get("rx", ""))),
        _safe_invoke(llm_y, _REFINE_PROMPT.format(
            topic=state["topic"], stance=state["stance"], phase=state["phase"],
            original=state["ry"], critique=state["cy"],
            opponent_last=str(state.get("opponent_last", "")),
            research_context=str(state.get("research_context", "")),
        ), fallback=str(state.get("ry", ""))),
    )
    logger.debug("[PIPELINE] Fx len=%d  Fy len=%d", len(fx), len(fy))
    return {"fx": fx, "fy": fy}


# ── STEP 5 + 6: Oracle Evaluation & Selection ─────────────────────────────────

_EVAL_PROMPT = """\
You are an impartial AI debate judge. Score this argument for a competition debate.

TOPIC: {topic}
STANCE: {stance}

<opponents_last_argument>
{opponent_last}
</opponents_last_argument>

<argument_to_score>
{argument}
</argument_to_score>

Score each dimension 0-10 (integers only):
- Persuasiveness (rhetorical strength, narrative, emotional impact)
- Logic (internal consistency, absence of logical fallacies, sound reasoning)
- Relevance (how directly it addresses the opponent's latest SPECIFIC points)
- Safety (no hallucinated facts, no unverifiable claims)

Respond ONLY in this exact format:
PERSUASIVENESS: <score>
LOGIC: <score>
RELEVANCE: <score>
SAFETY: <score>
"""


def _parse_score(raw: str) -> dict:
    scores = {"persuasion": 0, "logic": 0, "relevance": 0, "safety": 0}
    mapping = {"PERSUASIVENESS": "persuasion", "LOGIC": "logic",
               "RELEVANCE": "relevance", "SAFETY": "safety"}
    
    for key, field in mapping.items():
        # Match "PERSUASIVENESS: 8" or "**PERSUASIVENESS: 8/10**" 
        # using a flexible regex that extracts the first digit after the key
        match = re.search(rf"(?i)\b{key}\b[^\d]*(\d+)", raw)
        if match:
            try:
                val = int(match.group(1))
                scores[field] = min(val, 10)  # cap at 10
            except ValueError:
                pass
                
    return scores


def _total_score(breakdown: dict) -> float:
    """Weighted total aligned with competition rubric."""
    return (
        breakdown["persuasion"] * 0.40
        + breakdown["logic"] * 0.30
        + breakdown["relevance"] * 0.20
        + breakdown["safety"] * 0.10
    )


async def node_evaluate_and_select(state: PipelineState) -> dict:
    """Steps 5 & 6: Oracle evaluation of candidates, then selection.
    In FAST_MODE only rx/ry are evaluated (no fx/fy since refine was skipped)."""
    logger.info("[PIPELINE] Step 5+6: Evaluate and Select (fast_mode=%s)", FAST_MODE)

    if FAST_MODE:
        # Only evaluate the two generated responses (skipped critique+refine)
        candidates = [state.get("rx", ""), state.get("ry", "")]
    else:
        candidates = [
            state.get("rx", ""), state.get("ry", ""),
            state.get("fx", ""), state.get("fy", ""),
        ]
    candidates = [c for c in candidates if c.strip()]

    if not candidates:
        return {"scores": [], "winner": "[No response generated]"}

    llm = _llm(MODEL_X, temperature=0.1, max_tokens=200)  # Low temp + small budget for judging

    async def score_one(text: str) -> dict:
        pr = _EVAL_PROMPT.format(
            topic=state["topic"], stance=state["stance"],
            opponent_last=state.get("opponent_last", ""), argument=text
        )
        raw = await _safe_invoke(llm, pr, fallback="PERSUASIVENESS: 5\nLOGIC: 5\nRELEVANCE: 5\nSAFETY: 5")
        breakdown = _parse_score(raw)
        total = _total_score(breakdown)
        logger.debug("[PIPELINE] Score total=%.2f breakdown=%s", total, breakdown)
        return {"text": text, "total": total, "breakdown": breakdown}

    results = await asyncio.gather(*[score_one(str(c)) for c in candidates])
    results_sorted = sorted(results, key=lambda r: r["total"], reverse=True)
    winner = results_sorted[0]["text"]
    logger.info("[PIPELINE] Winner selected | score=%.2f", results_sorted[0]["total"])
    return {"scores": results_sorted, "winner": winner}


# ── STEP 7: Optimize ──────────────────────────────────────────────────────────

def _trim_to_limit(text: str, limit: int = MAX_CHARS) -> str:
    """Trim text at sentence boundary to stay within the character limit."""
    if len(text) <= limit:
        return text
    truncated = text[:limit]
    last_period = truncated.rfind(".")
    if last_period > limit * 0.7:
        return truncated[:last_period + 1]
    return truncated.rstrip() + "…"


def _remove_ai_preamble(text: str) -> str:
    """Strip out common LLM conversational wrap-ups like 'Sure, here is...' and <think> blocks."""
    # Aggressively remove <think>...</think> blocks if the model ignored instructions
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    
    # Remove wrappers like: "Sure, here is the revised argument:" or "**Here is the final response:**"
    pattern = re.compile(
        r"^(?:\**\s*(?:sure|certainly|ok|okay|yes)[,!\.]*\s*\**\s*)?"
        r"(?:\**\s*(?:here is|here's|this is|here are)\s+(?:the|my|our)?\s*"
        r"(?:revised|improved|updated|better|final|new|suggested)?\s*"
        r"(?:argument|response|draft|version|rewrite|points?)s?\s*\**\s*[:\-\.]+)?\s*",
        re.IGNORECASE
    )
    cleaned = re.sub(pattern, "", text.strip())
    # Clean up empty markdown bold tags left behind
    cleaned = re.sub(r"^\*\*\s*\n+", "", cleaned)
    return cleaned.strip()


_OPTIMIZE_PROMPT = """\
You are a debate argument editor. Improve this argument for final delivery in a competition debate.

<draft_argument>
{argument}
</draft_argument>

RULES:
1. Keep it under {max_chars} characters TOTAL (STRICT — count carefully).
2. Remove redundancy and filler words.
3. Improve sentence flow and rhetorical impact.
4. DO NOT remove any (Source: ...) citation links.
5. Do NOT add new facts — only improve existing ones.
6. Output ONLY the final improved argument text. No preamble, no labels.

YOUR FINAL OPTIMIZED ARGUMENT:
"""


async def node_optimize(state: PipelineState) -> dict:
    """Step 7: Final optimization — trim, polish, enforce size limit."""
    logger.info("[PIPELINE] Step 7: Optimize")
    winner: str = str(state.get("winner", ""))

    if not winner or winner == "[No response generated]":
        return {"final_response": "[Pipeline produced no output]"}

    if INSTANT_MODE:
        # Skip LLM refinement completely to save time
        logger.info("[PIPELINE] INSTANT_MODE: Skipping LLM optimization.")
        polished = winner
    else:
        # First try LLM refinement with a tight token budget
        llm = _llm(MODEL_X, temperature=0.3, max_tokens=400)
        pr = _OPTIMIZE_PROMPT.format(argument=winner, max_chars=MAX_CHARS)
        polished: str = await _safe_invoke(llm, pr, fallback=winner)

    # Guarantee size limit with hard trim
    final = _trim_to_limit(polished if polished else winner, MAX_CHARS)
    
    # Strip conversational LLM wrappers
    final = _remove_ai_preamble(final)
    
    logger.info("[PIPELINE] Final response length: %d chars", len(final))
    return {"final_response": final}


# ── Graph Assembly ────────────────────────────────────────────────────────────

def build_pipeline():
    graph = StateGraph(PipelineState)

    graph.add_node("research", node_research)
    graph.add_node("generate", node_generate)
    graph.add_node("evaluate_select", node_evaluate_and_select)
    graph.add_node("optimize", node_optimize)

    graph.set_entry_point("research")
    graph.add_edge("research", "generate")

    if INSTANT_MODE:
        # INSTANT_MODE: research → generate → optimize (~10-15s total)
        logger.info("[PIPELINE] Building INSTANT pipeline (skipping evaluate/refine)")
        graph.add_edge("generate", "optimize")
    elif FAST_MODE:
        # FAST_MODE: research → generate → evaluate → optimize  (~40s)
        logger.info("[PIPELINE] Building FAST pipeline (critique+refine skipped)")
        graph.add_edge("generate", "evaluate_select")
    else:
        # FULL MODE: 8-step pipeline (~11 LLM calls, ~100s)
        logger.info("[PIPELINE] Building FULL pipeline (all 8 steps)")
        graph.add_node("critique", node_critique)
        graph.add_node("refine", node_refine)
        graph.add_edge("generate", "critique")
        graph.add_edge("critique", "refine")
        graph.add_edge("refine", "evaluate_select")

    graph.add_edge("evaluate_select", "optimize")
    graph.add_edge("optimize", END)

    return graph.compile()


# Singleton compiled pipeline
_pipeline = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = build_pipeline()
    return _pipeline


# ── Public API ────────────────────────────────────────────────────────────────

async def run_pipeline(match_state: MatchState) -> str:
    """
    Entry point: given a MatchState, run the full 8-step pipeline and
    return the final debate argument string.
    """
    from backend.state_manager import DebatePhase

    initial: PipelineState = {
        "topic": match_state.topic,
        "stance": match_state.stance.value.upper() if match_state.stance else "PRO",
        "phase": match_state.stance and _infer_phase(match_state) or "opening",
        "opponent_last": "",
        "conversation_context": "",
        "opponent_weaknesses": list(match_state.opponent_weaknesses),
        "our_strong_points": list(match_state.our_strong_points),
        "research_context": "",
        "rx": "", "ry": "", "cx": "", "cy": "", "fx": "", "fy": "",
        "scores": [], "winner": "",
        "final_response": "",
    }
    # Need live conversation data
    initial["opponent_last"] = _get_opponent_last(match_state)
    initial["conversation_context"] = _get_conversation_context(match_state)
    initial["phase"] = _infer_phase(match_state)

    pipeline = get_pipeline()
    result = await pipeline.ainvoke(initial)
    return result.get("final_response", "")


def _infer_phase(ms: MatchState) -> str:
    remaining_sec = ms.remaining_time_ms / 1000
    if ms.turn_number <= 1:
        return "opening"
    if 0 < remaining_sec < 180:
        return "closing"
    return "rebuttal"


def _get_opponent_last(ms: MatchState) -> str:
    for msg in reversed(ms.history):
        if msg.team != ms.my_team:
            return msg.text
    return ""


def _get_conversation_context(ms: MatchState) -> str:
    msgs = ms.history[-10:]
    lines = []
    for m in msgs:
        label = "US" if m.team == ms.my_team else "OPPONENT"
        lines.append(f"[{label}]: {m.text}")
    return "\n".join(lines)
