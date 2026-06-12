# Parking Reservation Chatbot — Stage 4: Multi-Agent Supervisor

> **Stage 4 of 4** — A single supervisor entry point that routes any user intent to the correct
> sub-agent or tool: information questions → RAG agent, booking requests → HITL agent,
> direct lookups → MCP tools.

**`104 tests passing (supervisor suite)`** · **`All 4 stages complete`** · **`3 deterministic routing paths`**

---

## What This Stage Adds (on top of Stages 1–3)

| Capability | Details |
|---|---|
| Single entry point | One `supervisor_node` handles all intents — no manual routing by the caller |
| LLM-based routing | One Groq call dispatches to the right sub-agent or MCP tool |
| 3 deterministic pre-LLM paths | Closing pass, short-circuit retry, and mid-booking short-circuit fire before any LLM call |
| RAG sub-agent delegation | Full Stage 1 agent graph called as a sub-graph |
| HITL sub-agent delegation | Full Stage 2 HITL graph called as a sub-graph |
| Direct MCP tool execution | Supervisor can call `check_availability`, `list_parking_spaces`, `search_parking_info` in one turn |
| Full demo suite | 4 verified paths: `info`, `lookup`, `approve`, `refuse_then_retry` |

---

## Architecture

```
User message
  │
  ▼
supervisor_node  (async LangGraph node)
  │
  │  Path 1: Closing pass
  │  After returning from sub-agent → reset route=None (no LLM call)
  │
  │  Path 2: Retry short-circuit
  │  booking_retry_pending = True → route directly to hitl_agent (no LLM call)
  │
  │  Path 2.5: Mid-booking short-circuit
  │  user_name is set but booking not complete → route to hitl_agent (no LLM call)
  │
  │  Path 3: LLM routing
  │  One Groq call → decides route or tool call
  │
  ├── route = "rag_agent"   ──► RAG Agent (Stage 1 graph)  ──► response ──► supervisor
  ├── route = "hitl_agent"  ──► HITL Agent (Stage 2 graph) ──► interrupt or response
  └── MCP tool call         ──► execute tool ──► synthesise reply ──► response
```

---

## Task Requirements Met

### Stage 4 — Multi-Agent Supervisor

| # | Requirement | What was built | Key file |
|---|---|---|---|
| 1 | Supervisor state | `SupervisorState` TypedDict — union of all sub-agent fields + `route`, `booking_retry_pending` | `src/parking_chatbot/supervisor/state.py` |
| 2 | Supervisor tools | `check_availability`, `list_parking_spaces`, `search_parking_info` (MCP tool wrappers) | `src/parking_chatbot/supervisor/tools.py` |
| 3 | Supervisor node | 3 deterministic paths → LLM routing fallback; `_extract_retry_after` for rate-limit hints | `src/parking_chatbot/supervisor/nodes.py` |
| 4 | Sub-agent nodes | `rag_agent_node` — wraps Stage 1 graph; `hitl_agent_node` — wraps Stage 2 HITL graph | `src/parking_chatbot/supervisor/nodes.py` |
| 5 | Supervisor graph | `build_supervisor_graph(checkpointer)` — full StateGraph assembly with all routing edges | `src/parking_chatbot/supervisor/graph.py` |
| 6 | Refuse → retry cycle | `booking_retry_pending` short-circuit preserves HITL state across supervisor turns | `src/parking_chatbot/supervisor/nodes.py` |
| 7 | Rate-limit handling | Exponential back-off in `_invoke_llm_sync`; human-readable wait hint in error message | `src/parking_chatbot/hitl/nodes.py` |
| 8 | Interactive demo | 4 paths: `info`, `lookup`, `approve`, `refuse_then_retry` | `supervisor_demo.py` |
| 9 | Supervisor routing tests | 17 tests — routing unit tests (mock LLM) | `tests/test_supervisor_routing.py` |
| 10 | Supervisor HITL integration | 14 tests — full approve + retry cycle through supervisor | `tests/test_supervisor_hitl.py` |
| 11 | Supervisor RAG integration | 10 tests — RAG path + MCP tool path through supervisor | `tests/test_supervisor_rag.py` |
| 12 | Supervisor state tests | 10 tests — state field defaults, merging | `tests/test_supervisor_state.py` |
| 13 | Supervisor tools tests | 10 tests — tool function behaviour | `tests/test_supervisor_tools.py` |

---

## Three Deterministic Routing Paths

The supervisor evaluates these in order **before** making any LLM call:

### Path 1 — Closing Pass

```python
if state.get("route") is not None and not state.get("booking_retry_pending"):
    return {"route": None}   # reset; next message gets fresh LLM routing
```

Called after returning from a sub-agent. Resets `route` to `None` without spending a token.

### Path 2 — Retry Short-Circuit

```python
if state.get("booking_retry_pending"):
    return {"route": "hitl_agent"}   # no LLM call
```

When an approver refuses a booking, `refused_node` sets `booking_retry_pending = True`.
The user sends a new message; the supervisor sends it straight back to HITL,
preserving all collected fields (name, plate, times, space).

### Path 2.5 — Mid-Booking Short-Circuit

```python
if bool(state.get("user_name")) and not booking_complete:
    return {"route": "hitl_agent"}   # no LLM call
```

Prevents the LLM from misrouting mid-conversation — once a booking has started
(user_name is set), the supervisor routes to HITL without asking the LLM.

### Path 3 — LLM Routing

One Groq call with the bound supervisor tools. The LLM either:
- Returns `route = "rag_agent"` (information question)
- Returns `route = "hitl_agent"` (booking intent)
- Makes a tool call to `check_availability`, `list_parking_spaces`, or `search_parking_info` (direct lookup)

---

## Quick Start

> Stage 4 **includes** Stages 1–3. Follow these steps from scratch.

### Prerequisites

- Python **3.11** or higher
- Free [Groq API key](https://console.groq.com)

### Step 1 — Clone and Install

```bash
git clone https://git.epam.com/b_sajay/parking-reservation-chatbot.git
cd parking-reservation-chatbot
git checkout stage-4

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -e ".[dev]"
```

### Step 2 — Configure

```bash
cp .env.example .env
# Set GROQ_API_KEY=gsk_your_actual_key_here
```

### Step 3 — Seed the Databases

```bash
python scripts/seed_sqlite.py
python scripts/seed_vector_db.py
```

### Step 4 — Run the Supervisor Demo

**Information routing (RAG sub-agent):**

```bash
python supervisor_demo.py --path info
```

```
[USER]  What are the operating hours?
→ supervisor routes to rag_agent (Path 3 — LLM routing)
[BOT]   The parking facility is open Monday–Friday 06:00–22:00 ...
```

**Direct lookup (MCP tool, no sub-agent):**

```bash
python supervisor_demo.py --path lookup
```

```
[USER]  Which spaces are available tomorrow 10am–12pm UTC?
→ supervisor calls check_availability tool directly (Path 3 — tool call)
[BOT]   Available spaces: A-01 (Standard), B-02 (EV) ...
```

**Full booking — approve:**

```bash
python supervisor_demo.py --path approve
```

```
[USER]  I want to book space A-01 ...
→ supervisor routes to hitl_agent (Path 3, then Path 2.5 mid-booking)
[BOT]   [collects fields, checks availability, interrupts for approval]
[APPROVER] approve
[BOT]   Reservation confirmed! ID: 3f2a1b4c-...
```

**Full booking — refuse then retry:**

```bash
python supervisor_demo.py --path refuse_then_retry
```

```
→ booking refused → booking_retry_pending = True
→ user sends new message → Path 2 short-circuit → HITL agent
→ second booking approved
```

**All 4 paths:**

```bash
python supervisor_demo.py
```

### Step 5 — Run the Full Test Suite

```bash
pytest -q
# 104 supervisor tests + all earlier stages, 0 failures
```

Run supervisor tests only:

```bash
pytest tests/test_supervisor_routing.py tests/test_supervisor_hitl.py tests/test_supervisor_rag.py tests/test_supervisor_state.py tests/test_supervisor_tools.py -v
```

---

## Project Structure (Stage 4 additions highlighted)

```
parking-reservation-chatbot/
├── supervisor_demo.py               ← NEW Stage 4 demo (4 paths)
├── src/parking_chatbot/
│   ├── supervisor/                  ← NEW in Stage 4
│   │   ├── __init__.py
│   │   ├── state.py                 SupervisorState TypedDict
│   │   ├── tools.py                 Supervisor tool wrappers (3 MCP tools)
│   │   ├── nodes.py                 supervisor_node · rag_agent_node · hitl_agent_node
│   │   └── graph.py                 build_supervisor_graph(checkpointer)
│   ├── mcp/                         Stage 3 (unchanged)
│   ├── hitl/                        Stage 2 (unchanged)
│   ├── agent/                       Stage 1 (unchanged)
│   ├── rag/                         Stage 1 (unchanged)
│   ├── db/                          Stage 1 (unchanged)
│   ├── guardrails/                  Stage 1 (unchanged)
│   └── evaluation/                  Stage 1 (unchanged)
└── tests/
    ├── test_supervisor_routing.py   17 — routing paths (mock LLM)
    ├── test_supervisor_hitl.py      14 — approve + retry cycle through supervisor
    ├── test_supervisor_rag.py       10 — RAG path + MCP tool path
    ├── test_supervisor_state.py     10 — state fields and merging
    └── test_supervisor_tools.py     10 — tool function behaviour
```

---

## Test Coverage (Stage 4)

| Test file | Count | What it covers |
|---|---|---|
| `test_supervisor_routing.py` | 17 | All 3 deterministic paths, LLM routing to RAG and HITL, MCP tool call path |
| `test_supervisor_hitl.py` | 14 | Full approve cycle through supervisor, refuse → retry → approve cycle |
| `test_supervisor_rag.py` | 10 | RAG sub-agent invocation, MCP tool execution + synthesis |
| `test_supervisor_state.py` | 10 | SupervisorState field defaults, `booking_retry_pending` behaviour |
| `test_supervisor_tools.py` | 10 | Supervisor tool wrappers (mock DB/retriever) |
| **Stage 4 subtotal** | **61** | (plus earlier stage tests) |
| Stage 3 (carried over) | 31 | MCP server |
| Stage 2 (carried over) | 106 | HITL graph |
| Stage 1 (carried over) | 297 | RAG chatbot |
| **Total across all stages** | **495+** | |

---

## Full System Demo Map

| Demo command | What it exercises |
|---|---|
| `python scripts/demo_conversation.py` | Stage 1 — RAG chatbot end-to-end |
| `python hitl_demo.py --path approve` | Stage 2 — approve path |
| `python hitl_demo.py --path refuse_then_retry` | Stage 2 — refuse → retry path |
| `python mcp_demo.py` | Stage 3 — all 4 MCP tools via subprocess |
| `python supervisor_demo.py --path info` | Stage 4 — information → RAG routing |
| `python supervisor_demo.py --path lookup` | Stage 4 — direct MCP tool call |
| `python supervisor_demo.py --path approve` | Stage 4 — full booking via HITL |
| `python supervisor_demo.py --path refuse_then_retry` | Stage 4 — refuse → retry via supervisor |

---

## Architecture Decision Record

| Decision | Rationale |
|---|---|
| Supervisor pattern | Routing is a pure function — unit-testable without any LLM calls. Deterministic paths fire before the LLM, keeping token cost and latency minimal |
| 3 pre-LLM paths | Each path handles a specific case where LLM routing would be redundant or error-prone (closing pass, retry cycle, mid-booking continuity) |
| Read-only MCP tools in supervisor | Supervisor can answer lookup questions in one turn without delegating to a sub-agent — lower latency, fewer tokens |
| HITL compiled without own checkpointer | The supervisor graph owns the `MemorySaver`; the HITL sub-graph inherits it. This ensures all state (including interrupt/resume) is managed by one checkpointer |
| Explicit `ToolMessage` after supervisor handoff | LangChain/Groq requires every `AIMessage` with `tool_calls` to be followed by a matching `ToolMessage`. Omitting it causes the LLM to silently skip tool execution |
| `_extract_retry_after` helper | Parses Groq's `retry_after` from 429 responses and includes the wait time in the user-facing message — prevents the user from retrying too early |

---

## Tech Stack (Full System)

| Component | Technology |
|---|---|
| Language | Python 3.11+ |
| LLM | Groq — `llama-3.3-70b-versatile` (free tier) |
| LLM framework | LangChain (tools, messages, runnable protocol) |
| Agent orchestration | LangGraph (`StateGraph`, `interrupt`, `Command`, sub-graphs) |
| State persistence | `MemorySaver` checkpointer (in-memory across requests) |
| Vector store | ChromaDB (cosine similarity, persistent local) |
| Embeddings | `all-MiniLM-L6-v2` via sentence-transformers |
| Database | SQLite + aiosqlite (async) |
| Data validation | Pydantic v2 + pydantic-settings |
| MCP server | `FastMCP` (stdio transport) |
| PII filtering | Regex guardrail (Presidio backend optional) |
| Testing | pytest + pytest-asyncio (AUTO mode) |

---

*Built as part of the EPAM AI/ML Engineering Training Program.*
