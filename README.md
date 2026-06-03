# Parking Reservation Chatbot

> A production-grade multi-agent parking reservation chatbot built on LangGraph,
> demonstrating RAG, human-in-the-loop approval, MCP protocol integration, and
> supervisor orchestration across four independently deliverable stages.

**`508 tests passing`** · **`4 stages complete`** · **`All routing paths live-verified`**

---

## Architecture

```mermaid
flowchart TD
    U([User]) --> S["Supervisor Node\n(async LangGraph)"]

    S -->|"route = rag_agent"| R["RAG Agent\nChromaDB · Groq · cosine retrieval"]
    S -->|"route = hitl_agent"| H["HITL Agent\nCollect → Validate → Availability → Interrupt"]
    S -->|"MCP tool call"| M["MCP Tools\ncheck_availability · list_spaces · search_info"]
    S -->|"booking_retry_pending = True\n(no LLM call)"| H

    H -->|"interrupt()"| A{Human Approver}
    A -->|approve| DB[(SQLite)]
    A -->|"refuse → retry"| H

    R --> S
    H --> S
    M --> S
    S --> U
```

**PII scope** — real data reaches only the human approver; all user-facing output is filtered:

```mermaid
flowchart LR
    Raw["name · plate · email"] -->|"unfiltered"| AP["Human Approver\n(interrupt payload)"]
    Raw -->|"regex PII filter"| UM["User messages\n(approved / refused nodes)"]
    Raw -->|"regex PII filter"| MC["MCP tool responses\n(all 4 tools)"]
```

---

## Features by Stage

### Stage 1 — RAG Chatbot

- Conversational Q&A over a parking facility knowledge base (hours, pricing, policies, FAQs)
- ChromaDB vector store with `all-MiniLM-L6-v2` embeddings, cosine similarity, threshold = 0.70
- Groq `llama-3.3-70b-versatile` LLM for synthesis
- Three LangChain tools: `search_parking_info` (RAG), `check_availability` (SQLite), `save_reservation_details` (SQLite)
- Regex PII guardrail (email, phone, national ID) on all outbound messages
- **Recall@5 = 1.00** across 10 representative evaluation queries

### Stage 2 — Human-in-the-Loop Booking

- Conversational field collection: first name, surname, plate, space ID, start/end time (UTC)
- Per-field Pydantic validation (plate regex, UTC datetime parse) with inline error feedback
- Real-time availability check before surfacing to approver; alternatives listed on conflict
- `interrupt()` / `Command(resume=…)` approval gate — full graph state persisted by `MemorySaver`
- `booking_retry_pending` flag preserves collected details across refuse/retry cycles
- PII scope: full details in interrupt payload (approver), redacted in user-facing confirmation

### Stage 3 — MCP Server

- Four read-only tools over stdio: `search_parking_info`, `check_availability`, `get_reservation_status`, `list_parking_spaces`
- Intentionally write-free: all mutation paths are guarded by the Stage 2 HITL workflow
- PII filter applied at the MCP protocol boundary before any data leaves the server process
- Follows the MCP stdio specification; compatible with any compliant MCP client

### Stage 4 — Multi-Agent Supervisor

- Single entry point routes any intent: information → RAG, booking → HITL, lookups → MCP tools direct
- Three deterministic paths in `supervisor_node` (ordered, evaluated in sequence):
  1. **Closing pass** — reset `route=None` after returning from a sub-agent (no LLM call)
  2. **Short-circuit retry** — `booking_retry_pending=True` routes straight to HITL (no LLM call)
  3. **LLM routing** — one Groq call dispatches to the correct tool or sub-agent
- Explicit `ToolMessage` after every supervisor handoff satisfies the LangChain message protocol
- All four demo paths (`info`, `lookup`, `approve`, `refuse_then_retry`) live-verified with Groq

---

## Quick Start

**Prerequisites:** Python 3.11+, a free [Groq API key](https://console.groq.com)

```bash
# 1. Install
pip install -r requirements.txt

# 2. Configure
cp .env.example .env
# edit .env — set GROQ_API_KEY

# 3. Seed databases
python scripts/seed_sqlite.py          # parking spaces → SQLite
python scripts/seed_vector_db.py       # knowledge base → ChromaDB

# 4. Run demos  (one command per stage)
python scripts/demo_conversation.py                        # Stage 1 — RAG chatbot
python hitl_demo.py --path approve                         # Stage 2 — HITL booking
python mcp_demo.py                                         # Stage 3 — MCP server
python supervisor_demo.py --path refuse_then_retry         # Stage 4 — multi-agent

# 5. Run all tests
pytest -q                                                  # 508 tests, ~90 s
```

---

## Project Structure

```
parking-reservation-chatbot/
├── src/parking_chatbot/
│   ├── agent/          # Stage 1 — RAG tools, LangGraph agent, chat entrypoint
│   ├── rag/            # Embeddings, retriever, ChromaDB vector store
│   ├── evaluation/     # RAG evaluation harness (Recall@K)
│   ├── hitl/           # Stage 2 — HITL state, nodes, graph
│   ├── mcp/            # Stage 3 — MCP server (4 read-only tools)
│   ├── supervisor/     # Stage 4 — supervisor state, tools, node, graph
│   ├── db/             # Async SQLite layer (ParkingDB)
│   ├── guardrails/     # PII filter (regex; optional Presidio backend)
│   ├── models.py       # Pydantic models: ParkingSpace, Reservation, UserDetails
│   └── config.py       # Settings via pydantic-settings + .env
├── tests/              # 508 tests across all stages
├── scripts/            # seed_sqlite.py · seed_vector_db.py · demo_conversation.py
├── data/               # ChromaDB store + SQLite database (git-ignored)
├── hitl_demo.py        # Stage 2 live demo
├── mcp_demo.py         # Stage 3 live demo
├── supervisor_demo.py  # Stage 4 live demo (4 paths, telemetry probes included)
├── diagnose_refuse_retry.py  # Offline mock diagnostic — no LLM needed
├── PROGRESS.md         # Milestone-by-milestone engineering history
└── requirements.txt
```

---

## Architecture Decisions

| Decision | Rationale |
|---|---|
| **Supervisor pattern** | Routing is a pure function — unit-testable without any LLM calls. Deterministic paths (closing pass, short-circuit) fire before the LLM, keeping token cost and latency minimal. |
| **Read-only MCP** | Hard security boundary: external agents can query but never mutate. All writes require the Stage 2 HITL approval flow, ensuring every reservation has a human decision in the audit trail. |
| **HITL via `interrupt()` + checkpointer** | Graph state is atomically persisted before suspension. Resume picks up exactly where it left off — stable reservation IDs, no duplicated DB writes, correct across slow human approvals. |
| **PII scope split** | The approver is a trusted internal role who needs real data to verify the request. End users and external MCP clients always receive filtered output — same code path enforces both guarantees. |
| **Explicit `ToolMessage` after supervisor handoff** | LangChain/Groq requires every `AIMessage` with `tool_calls` to be followed by a matching `ToolMessage`. Omitting it causes the collect LLM to silently skip field extraction — the hardest bug found in this project. |

---

## Tech Stack

| Component | Technology |
|---|---|
| Agent orchestration | LangGraph 0.2+ (`StateGraph`, `interrupt`, `Command`) |
| LLM | Groq — `llama-3.3-70b-versatile` |
| LLM framework | LangChain (tools, messages, runnable protocol) |
| Vector store | ChromaDB (cosine similarity, persistent local) |
| Embeddings | `all-MiniLM-L6-v2` via sentence-transformers |
| Database | SQLite + aiosqlite (async) |
| Data validation | Pydantic v2 + pydantic-settings |
| Agent protocol | MCP — Model Context Protocol (stdio transport) |
| PII filtering | Regex guardrail (Presidio backend optional) |
| Testing | pytest + pytest-asyncio (508 tests, AUTO mode) |

---

## Test Coverage

**508 tests across 4 stages — 0 failures**

| Stage | Tests | Notes |
|---|---|---|
| Stage 1 — RAG | 297 | Unit + integration; real ChromaDB, mock LLM |
| Stage 2 — HITL | 106 | Graph integration with real checkpointer, mock LLM |
| Stage 3 — MCP | 31 | Unit + subprocess smoke tests |
| Stage 4 — Supervisor | 74 | Routing unit tests + HITL integration |

All integration tests use mock LLMs against real graph + checkpointer. No live API calls required to run `pytest`.

---

## Engineering Notes

- **Milestone history** — [PROGRESS.md](PROGRESS.md) documents every milestone with architecture notes, calibration results, design decisions, and commit hashes.
- **Diagnostic methodology** — The `refuse_then_retry` path was debugged with `diagnose_refuse_retry.py` (offline mock flow proving the graph is correct) and per-call telemetry in `supervisor_demo.py`. Root cause: Groq packed `"Jordan Retry"` into a single `name` field, leaving `surname` unset and `fields_complete() = False`. Fixed by using explicit `First name: / Surname:` labels in demo messages.
- Built as part of the **EPAM AI/ML Engineering Training Program**.
