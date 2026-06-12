# Parking Reservation Chatbot — Stage 2: Human-in-the-Loop Booking

> **Stage 2 of 4** — Extends the Stage 1 RAG chatbot with a full conversational booking workflow,
> real-time availability checking, and a **human approval gate** using LangGraph `interrupt()`.

**`403 tests passing`** · **`Stage 1 included`** · **`interrupt() / Command(resume=…) pattern`**

---

## What This Stage Adds (on top of Stage 1)

| Capability | Details |
|---|---|
| Conversational field collection | LLM gathers name, surname, plate, space ID, start/end time through natural dialogue |
| Per-field Pydantic validation | Plate regex, UTC datetime parse, cross-field checks (end > start) |
| Real-time availability check | SQLite overlap query before presenting to approver; up to 5 alternatives listed on conflict |
| Human approval gate | Graph **pauses** with `interrupt()`, resumes with `Command(resume={…})` |
| Refuse → retry cycle | `booking_retry_pending` flag preserves all collected fields across a refuse/retry round-trip |
| PII scope enforcement | Full details in approver payload (trusted role); PII-filtered in all user-facing messages |
| Double-booking guard | `approved_node` re-checks availability immediately before DB write |

---

## Architecture

```
START
  │
  ▼
collect_node  ◄──────────────────────────────────────────────────────┐
  │ fields complete?                                                   │
  │ yes                                                               │
  ▼                                                                   │
validate_node ──► collect_error? ──yes──► collect_node (loops)       │
  │ no error                                                          │
  ▼                                                                   │
availability_node ──► collect_error? ──yes──► collect_node ──────────┘
  │ no error (space confirmed free)
  ▼
approval_node  ◄══════ interrupt() ══════► Human Approver
  │
  ├── "approve" ──► approved_node ──► double-booking guard ──► SQLite INSERT ──► END
  │
  └── "refuse"  ──► refused_node ──► END
                         │
              (user sends new message → collect_node via START)
```

**State flows through one TypedDict (`HitlState`) across all nodes and across interrupt/resume.**

---

## Task Requirements Met

### Stage 2 — Human-in-the-Loop

| # | Requirement | What was built | Key file |
|---|---|---|---|
| 1 | HITL state | `HitlState` TypedDict with 13 fields covering all booking attributes | `src/parking_chatbot/hitl/state.py` |
| 2 | Conversational collection | `collect_node` — LLM dialogue, processes 8 split tool calls, proactive space listing | `src/parking_chatbot/hitl/nodes.py` |
| 3 | Per-field validation | `validate_node` — plate regex, UTC parse, cross-field checks; generates `pending_reservation_id` once | `src/parking_chatbot/hitl/nodes.py` |
| 4 | Availability check | `availability_node` — SQLite overlap query; lists up to 5 same-type alternatives on conflict | `src/parking_chatbot/hitl/nodes.py` |
| 5 | Human approval gate | `approval_node` — builds approver payload (unredacted), calls `interrupt()`, extracts decision on resume | `src/parking_chatbot/hitl/nodes.py` |
| 6 | Approved path | `approved_node` — re-checks availability, writes APPROVED reservation, PII-filtered confirmation | `src/parking_chatbot/hitl/nodes.py` |
| 7 | Refused path | `refused_node` — PII-filtered decline; resets approval fields; keeps personal details for retry | `src/parking_chatbot/hitl/nodes.py` |
| 8 | Compiled HITL graph | `build_hitl_graph(checkpointer)` — full StateGraph assembly | `src/parking_chatbot/hitl/graph.py` |
| 9 | Interactive demo | `hitl_demo.py` — approve and refuse paths, real LLM, real SQLite | `hitl_demo.py` |

---

## HitlState Fields

| Field | Set by | Purpose |
|---|---|---|
| `messages` | all nodes | Full conversation history (`add_messages` reducer) |
| `user_name` | `collect_node` | First name |
| `user_surname` | `collect_node` | Surname |
| `user_car_number` | `collect_node` | Plate — uppercase-normalised by `UserDetails` |
| `reservation_space_id` | `collect_node` | Chosen space (cleared by `availability_node` on conflict) |
| `reservation_start_time` | `collect_node` | UTC ISO-8601 string |
| `reservation_end_time` | `collect_node` | UTC ISO-8601 string |
| `pending_reservation_id` | `validate_node` **only** | UUID — stable across interrupt/resume |
| `available_alternatives` | `availability_node` | JSON list when chosen space is taken |
| `approval_decision` | `approval_node` (post-resume) | `"approve"` or `"refuse"` |
| `refusal_reason` | `approval_node` (post-resume) | Optional free-text from approver |
| `collect_error` | `validate_node`, `availability_node` | Error message surfaced back to LLM |
| `booking_retry_pending` | `refused_node` | `True` → supervisor short-circuits to HITL on next message |

---

## Four Safety Guarantees

| # | Guarantee | Where enforced |
|---|---|---|
| 1 | **Availability gate** — only confirmed-free spaces reach the approver | `availability_node` overlap query |
| 2 | **PII scope** — real plate/name in interrupt payload (trusted role); filtered in all user messages | `approved_node` / `refused_node` apply PII filter |
| 3 | **UUID stability** — `pending_reservation_id` generated once in `validate_node`, never recreated on resume | `approval_node` reads but never writes the ID |
| 4 | **Double-booking guard** — `approved_node` re-checks availability before DB write | `approved_node` second availability call |

---

## Quick Start

> Stage 2 **includes** Stage 1. Follow these steps from scratch.

### Prerequisites

- Python **3.11** or higher
- Free [Groq API key](https://console.groq.com)

### Step 1 — Clone and Install

```bash
git clone https://git.epam.com/b_sajay/parking-reservation-chatbot.git
cd parking-reservation-chatbot
git checkout stage-2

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
python scripts/seed_sqlite.py       # 10 parking spaces → SQLite
python scripts/seed_vector_db.py    # 27 docs → ChromaDB
```

### Step 4 — Run the HITL Demo

**Approve path** (booking accepted):

```bash
python hitl_demo.py --path approve
```

Expected flow:

```
[USER]  I want to book a parking space.
[BOT]   Sure! Available spaces: A-01 (Standard £2.50/hr), ...
        What is your first name?
[USER]  Alice
[BOT]   Got your name. What is your surname?
[USER]  Smith, plate AB12CDE, space A-01, tomorrow 10:00–12:00 UTC
[BOT]   Got all details! Checking availability...
        [INTERRUPT — approver receives unredacted payload]
        decision: approve
[BOT]   Your reservation has been confirmed! ID: 3f2a1b4c-...
        Space A-01 · 10:00–12:00 UTC
```

**Refuse → retry path** (booking declined, user tries again):

```bash
python hitl_demo.py --path refuse_then_retry
```

**All demo paths at once:**

```bash
python hitl_demo.py
```

### Step 5 — Programmatic Approval (HITL API)

```python
import asyncio
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from parking_chatbot.hitl.graph import build_hitl_graph

graph = build_hitl_graph(MemorySaver())
config = {"configurable": {"thread_id": "demo-001"}}

# Collection turns
await graph.ainvoke(
    {"messages": [HumanMessage("Book A-01 for Alice Smith, AB12CDE, 2030-07-01 10:00–12:00 UTC")]},
    config,
)

# Read the approver payload
snapshot = graph.get_state(config)
payload = snapshot.tasks[0].interrupts[0].value
print(payload)  # unredacted booking details

# Approve
await graph.ainvoke(Command(resume={"decision": "approve"}), config)

# Refuse
await graph.ainvoke(Command(resume={"decision": "refuse", "reason": "Invalid plate"}), config)
```

### Step 6 — Run the Tests

```bash
pytest -q
# 403 tests, ~45 s, 0 failures
```

Run Stage 2 tests only:

```bash
pytest tests/test_hitl_state.py tests/test_hitl_nodes.py tests/test_hitl_m5.py tests/test_hitl_graph.py -v
```

---

## Project Structure (Stage 2 additions highlighted)

```
src/parking_chatbot/
├── hitl/                        ← NEW in Stage 2
│   ├── __init__.py
│   ├── state.py                 HitlState TypedDict (13 fields)
│   ├── nodes.py                 collect · validate · availability · approval · approved · refused
│   └── graph.py                 build_hitl_graph(checkpointer) → CompiledGraph
├── agent/                       Stage 1 (unchanged)
├── rag/                         Stage 1 (unchanged)
├── db/                          Stage 1 (unchanged)
├── guardrails/                  Stage 1 (unchanged)
└── evaluation/                  Stage 1 (unchanged)

hitl_demo.py                     ← NEW interactive demo
tests/
├── test_hitl_state.py           14 tests — state helpers, field defaults
├── test_hitl_nodes.py           34 tests — collect_node, validate_node unit tests
├── test_hitl_m5.py              29 tests — availability/approval/approved/refused nodes
└── test_hitl_graph.py           29 tests — full graph integration with MemorySaver
```

---

## Test Coverage (Stage 2)

| Test file | Count | What it covers |
|---|---|---|
| `test_hitl_state.py` | 14 | `HitlState` field defaults, `fields_complete()` helper |
| `test_hitl_nodes.py` | 34 | `collect_node` tool dispatch, `validate_node` error paths |
| `test_hitl_m5.py` | 29 | `availability_node` conflict, `approval_node` interrupt payload, `approved_node` double-booking guard, `refused_node` PII filter |
| `test_hitl_graph.py` | 29 | Full approve path, refuse path, retry cycle, UUID stability |
| **Stage 2 subtotal** | **106** | |
| Stage 1 (carried over) | 297 | See Stage 1 README |
| **Total** | **403** | |

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| `interrupt()` + `MemorySaver` | Graph state is atomically persisted before suspension. Resume picks up exactly where it left off — no duplicated DB writes, stable across slow human reviews |
| `pending_reservation_id` set in `validate_node` only | `approval_node` re-executes on every resume; generating the UUID there would create a new ID each time |
| 8 split tool calls instead of one multi-field tool | Groq's API rejects tools with optional parameters as `null`. Each tool takes exactly one required arg, eliminating 400 errors |
| `booking_retry_pending` flag | Supervisor (Stage 4) reads this flag to skip LLM routing and send the user straight back to the HITL agent, preserving all collected fields |
| Alternatives listed on conflict | Prevents dead-end when a space is taken — user can immediately choose another without starting over |
| PII split (approver vs user) | Approver is a trusted internal role who needs real data to verify the request; end users always receive filtered output |

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.11+ |
| LLM | Groq — `llama-3.3-70b-versatile` |
| Agent orchestration | LangGraph (`StateGraph`, `interrupt`, `Command`) |
| State persistence | `MemorySaver` checkpointer |
| Database | SQLite + aiosqlite |
| Data validation | Pydantic v2 |
| PII filtering | Regex guardrail |
| Testing | pytest + pytest-asyncio (AUTO mode) |

---

*Built as part of the EPAM AI/ML Engineering Training Program.*
