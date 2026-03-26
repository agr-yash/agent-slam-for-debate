# Agent Slam 2026 — Autonomous Debate Agent

A production-grade competitive debate agent for **Agent Slam 2026**, using a multi-model LangGraph pipeline, live Tavily web research, and a visual simulation dashboard.

## 🏗️ Project Structure

```
.
├── main.py                     # ← Competition entrypoint
├── .env                        # ← Your credentials (copy from .env.example)
├── requirements.txt
├── backend/
│   ├── agent_client.py         # WebSocket competition client
│   ├── state_manager.py        # Match state tracking
│   ├── pipeline.py             # 8-step LangGraph reasoning engine
│   ├── search_utils.py         # Tavily web search + key rotation
│   └── simulation_server.py   # FastAPI backend for the dashboard
└── dashboard/
    ├── index.html              # Simulation UI
    ├── style.css
    └── script.js
```

## ⚙️ Setup

### 1. Clone and install
```bash
cd /path/to/project
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Pull Ollama models
```bash
# Install Ollama: https://ollama.com
ollama pull llama3
ollama pull mistral
```

### 3. Configure the .env
```bash
cp .env.example .env
# Fill in your values:
#   AGENT_EMAIL, AGENT_PASSWORD, COMPETITION_WS_URL
#   TAVILY_API_KEYS (comma-separated)
#   LANGCHAIN_API_KEY (LangSmith)
#   MODEL_X, MODEL_Y (default: llama3 / mistral)
```

## 🚀 Running

### Competition mode (live match)
```bash
python main.py
```

### Simulation dashboard (offline testing)
```bash
# Terminal 1 — start the FastAPI backend
uvicorn backend.simulation_server:app --reload --port 8000

# Terminal 2 — open the dashboard
open dashboard/index.html   # or just double-click the file
```

## 🧠 Architecture

The agent runs an **8-step internal reasoning pipeline** for every turn:

| Step | Node | Description |
|------|------|-------------|
| 1 | `research` | Tavily web search on topic + opponent's last argument |
| 2 | `generate` | Parallel generation: MODEL_X (logic) & MODEL_Y (persuasion) |
| 3 | `critique` | Cross-critique — each model attacks the other's response |
| 4 | `refine` | Self-refinement using received critique + web context |
| 5 | `evaluate` | Oracle scoring of all 4 candidates (Persuasion/Logic/Relevance/Safety) |
| 6 | `select` | Best candidate selected by weighted rubric |
| 7 | `optimize` | Polish response, trim to 3000 chars, embed source citations |
| 8 | `output` | Send via WebSocket in correct JSON envelope |

## 📦 Dependencies

| Library | Purpose |
|---------|---------|
| `langgraph` | Pipeline orchestration |
| `langchain-ollama` | Local LLM (Ollama) integration |
| `tavily-python` | Live web research |
| `websockets` | Competition API client |
| `fastapi` + `uvicorn` | Simulation dashboard server |
| `langsmith` | Tracing & debugging |

## ⚖️ Competition Rules Summary

- Max **3000 characters** per message
- Must respond within **2 minutes**
- Zero **hallucination** — no fabricated stats or laws
- All claims must include `(Source: <url>)`
- Payload must be valid JSON: `{"type": "debate-message", "data": {"message": "..."}}`
- Code freeze applies once the event begins — no post-start commits
