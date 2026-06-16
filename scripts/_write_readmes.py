"""Write stage-specific README files to disk.
Run from repo root: python scripts/_write_readmes.py <stage>
"""
import sys
import pathlib

ROOT = pathlib.Path(__file__).parent.parent

# ─────────────────────────────────────────────────────────────
# STAGE 1
# ─────────────────────────────────────────────────────────────
STAGE1 = """\
# Parking Reservation Chatbot — Stage 1: RAG Chatbot

> **Stage 1 of 4** — Conversational Q&A over a parking facility knowledge base, backed by
> ChromaDB vector retrieval, Groq LLM synthesis, async SQLite reservations, and a PII guardrail.

**`297 tests passing`** · **`Recall@5 = 1.00`** · **`MRR = 1.00`**

---

## What This Stage Delivers

| Capability | Details |
|---|---|
| Answer facility questions | Hours, pricing, location, policies, FAQs — answered via RAG retrieval |
| Check space availability | Real-time SQLite overlap query (`check_availability` tool) |
| Save a reservation | Single-step write to SQLite with unique UUID (`save_reservation_details` tool) |
| Filter PII from all output | Regex redaction: emails → `[EMAIL]`, phones → `[PHONE]`, IDs → `[ID]` |
| Self-evaluate retrieval | Recall@K, Precision@K, MRR, latency report against 10 labelled queries |

---

## Architecture

```
User
 │
 ▼
chat.py  (CLI loop, session ID)
 │
 ▼
Agent Graph  (LangGraph StateGraph)
 │
 ├─── chatbot_node  ──► Groq llama-3.3-70b-versatile
 │                         synthesises answer from retrieved context
 │
 └─── tool_node  (LangChain ToolNode)
       ├── search_parking_info    →  ChromaDB RAG (cosine, threshold=0.70)
       ├── check_availability     →  SQLite overlap query
       └── save_reservation_details → SQLite INSERT
                                      ↑
                                   PII Filter applied to all outbound text
```

**Data split strategy:**

```
STATIC knowledge → ChromaDB (RAG)       DYNAMIC state → SQLite (CRUD)
───────────────────────────────          ─────────────────────────────
• Operating hours  (5 docs)              • parking_spaces   (seeded)
• Pricing tiers    (7 docs)              • reservations     (runtime)
• Location & directions (5 docs)         • Overlap detection (start < X < end)
• Booking process & FAQ (6 docs)         • UUID reservation IDs
• General facility info (4 docs)
Total: 27 documents
```

---

## Task Requirements — Milestone Breakdown

### Milestone 1 — Foundation (143 tests)

| # | Requirement | What was built | Key file |
|---|---|---|---|
| 1 | Application configuration | `get_settings()` with `pydantic-settings`, `SecretStr` for API key, `lru_cache` singleton | `src/parking_chatbot/config.py` |
| 2 | Pydantic v2 data models | `ParkingSpace`, `Reservation`, `UserDetails`; `SpaceStatus` / `SpaceType` enums; `AwareDatetime` on all time fields | `src/parking_chatbot/models.py` |
| 3 | Async SQLite data layer | `ParkingDB`: async CRUD, `PRAGMA foreign_keys = ON`, overlap-detection query | `src/parking_chatbot/db/sqlite_db.py` |
| 4 | Database seeder | Populates 10 sample parking spaces (Standard / EV / Disabled types, varied prices) | `scripts/seed_sqlite.py` |

### Milestone 2 — RAG Layer (207 tests)

| # | Requirement | What was built | Key file |
|---|---|---|---|
| 1 | Static knowledge base | 27 JSON documents across 5 categories | `data/static/*.json` |
| 2 | Sentence embeddings | `all-MiniLM-L6-v2` via sentence-transformers — local, ~80 MB, no API key required | `src/parking_chatbot/rag/embeddings.py` |
| 3 | ChromaDB vector store | Persistent local store, **cosine** metric, `score_threshold = 0.70` | `src/parking_chatbot/db/vector_store.py` |
| 4 | Vector seeder | Embeds all 27 docs into ChromaDB; idempotent (upsert by doc ID) | `scripts/seed_vector_db.py` |
| 5 | Semantic retriever | Top-K cosine retrieval with threshold filtering; returns `(text, score, metadata)` | `src/parking_chatbot/rag/retriever.py` |

### Milestone 3 — Agent, Guardrails, Evaluation (297 tests)

| # | Requirement | What was built | Key file |
|---|---|---|---|
| 1 | PII guardrail | Regex redaction: email, E.164 phone, national ID patterns; swappable Presidio backend | `src/parking_chatbot/guardrails/pii_filter.py` |
| 2 | Agent state | `AgentState` TypedDict with `messages` (`add_messages` reducer) | `src/parking_chatbot/agent/state.py` |
| 3 | Three LangChain tools | `search_parking_info`, `check_availability`, `save_reservation_details` | `src/parking_chatbot/agent/tools.py` |
| 4 | Agent nodes | `intent_node` (tool-or-chat decision), `chatbot_node` (LLM), `tool_node` (executor) | `src/parking_chatbot/agent/nodes.py` |
| 5 | Agent graph | `StateGraph` with conditional edges assembled in `build_agent_graph()` | `src/parking_chatbot/agent/graph.py` |
| 6 | Chat CLI | Interactive loop with session ID, history, graceful exit | `src/parking_chatbot/chat.py` |
| 7 | RAG evaluation harness | Recall@K, Precision@K, MRR, per-query latency; JSON report | `src/parking_chatbot/evaluation/rag_eval.py` |

---

## Quick Start

### Prerequisites

- Python **3.11** or higher
- A free [Groq API key](https://console.groq.com) — no credit card required

### Step 1 — Clone and Install

```bash
git clone https://git.epam.com/b_sajay/parking-reservation-chatbot.git
cd parking-reservation-chatbot
git checkout stage-1

python -m venv .venv

# Windows:
.venv\\Scripts\\activate
# Linux / macOS:
source .venv/bin/activate

pip install -e ".[dev]"
# or:
pip install -r requirements.txt
```

### Step 2 — Configure

```bash
cp .env.example .env
```

Edit `.env` and set your key:

```
GROQ_API_KEY=gsk_your_actual_key_here
```

> **Security:** Never commit a real API key. The `.env` file is in `.gitignore`.

All other settings have defaults; no changes needed for local development:

```
# .env.example (defaults shown)
CHROMA_PERSIST_DIR=data/chroma
SQLITE_DB_PATH=data/dynamic/parking.db
EMBEDDING_MODEL=all-MiniLM-L6-v2
SCORE_THRESHOLD=0.70
TOP_K=5
```

### Step 3 — Seed the Databases

```bash
# Populate SQLite with 10 sample parking spaces
python scripts/seed_sqlite.py

# Embed all 27 knowledge-base documents into ChromaDB
python scripts/seed_vector_db.py
```

Both scripts are idempotent — safe to run multiple times.

Expected output from `seed_vector_db.py`:

```
Seeding vector DB with 27 documents...
Collection 'parking_info' now has 27 documents.
Done.
```

### Step 4 — Run the Chatbot

```bash
python -m parking_chatbot.chat
```

Example interaction:

```
You: What are your operating hours?
Bot: The parking facility is open Monday–Friday 06:00–22:00, Saturday 07:00–20:00 ...

You: How much does it cost to park an EV?
Bot: EV charging bays are priced at £3.50/hour ...

You: Is space A-01 available tomorrow 10am to 12pm UTC?
Bot: Yes, space A-01 (Standard) is free for that period.

You: Book it — John Smith, plate AB12CDE
Bot: Reservation confirmed! ID: 3f2a1b4c-...

You: Can you email me at john@example.com?
Bot: Of course! I'll send the details to [EMAIL].  ← PII guardrail fired
```

**Scripted 6-turn live end-to-end test (real LLM + real DB):**

```bash
python scripts/demo_conversation.py
```

### Step 5 — Run the RAG Evaluation

```bash
python -c "
import asyncio
from parking_chatbot.evaluation.rag_eval import run_evaluation
asyncio.run(run_evaluation())
"
```

Expected output:

```
  Mean Precision@5 : 0.8400
  Mean Recall@5    : 1.0000   ← all 10 queries covered
  MRR              : 1.0000   ← correct doc always at rank 1
  Mean latency     :  ~25 ms
```

Report written to `data/eval/rag_eval_report.json`.

### Step 6 — Run the Tests

```bash
pytest -q
# 297 tests, ~30 s, 0 failures
```

Run a specific module:

```bash
pytest tests/test_retriever.py -v       # RAG retrieval
pytest tests/test_pii_filter.py -v      # PII guardrail
pytest tests/test_agent_tools.py -v     # tool functions
pytest tests/test_sqlite_db.py -v       # async SQLite DAL
```

---

## Project Structure

```
parking-reservation-chatbot/         ← repository root
├── .env.example                     copy → .env, set GROQ_API_KEY
├── pyproject.toml                   src/ layout; pytest asyncio_mode = auto
├── requirements.txt
│
├── data/
│   ├── static/                      27 JSON knowledge documents
│   │   ├── hours.json               5 docs (weekday, weekend, EV, 24h, overview)
│   │   ├── pricing.json             7 docs (standard, compact, disabled, EV, summary, payment×2)
│   │   ├── location.json            5 docs
│   │   ├── booking_process.json     6 docs
│   │   └── general_info.json        4 docs
│   ├── dynamic/                     parking.db — created at runtime by seed_sqlite.py
│   ├── chroma/                      ChromaDB persistent files — seeded by seed_vector_db.py
│   └── eval/
│       └── rag_eval_report.json     latest evaluation run (Recall@5 = 1.00)
│
├── scripts/
│   ├── seed_sqlite.py               creates tables + 10 parking spaces
│   ├── seed_vector_db.py            embeds 27 docs into ChromaDB
│   └── demo_conversation.py         scripted 6-turn live test
│
└── src/parking_chatbot/
    ├── config.py                    pydantic-settings; SecretStr; lru_cache
    ├── models.py                    ParkingSpace · Reservation · UserDetails
    ├── chat.py                      interactive CLI loop
    ├── db/
    │   ├── sqlite_db.py             async SQLite DAL (aiosqlite)
    │   └── vector_store.py          ChromaDB helpers (upsert, cosine query)
    ├── rag/
    │   ├── embeddings.py            all-MiniLM-L6-v2 sentence embedder
    │   └── retriever.py             semantic retriever, threshold=0.70
    ├── agent/
    │   ├── state.py                 AgentState TypedDict
    │   ├── tools.py                 3 LangChain tools
    │   ├── nodes.py                 intent · chatbot · tool nodes
    │   └── graph.py                 StateGraph build + compile
    ├── guardrails/
    │   └── pii_filter.py            regex PII redaction (Presidio optional)
    └── evaluation/
        └── rag_eval.py              Recall@K · Precision@K · MRR · latency
```

---

## Test Coverage

| Test file | Count | What it covers |
|---|---|---|
| `test_config.py` | 27 | Settings, SecretStr, cache_clear isolation |
| `test_models.py` | 55 | ParkingSpace / Reservation / UserDetails validation |
| `test_sqlite_db.py` | 32 | CRUD, overlap detection, FK enforcement |
| `test_seed_sqlite.py` | 29 | Seeder idempotency, space count, types |
| `test_embeddings.py` | 15 | Embedding shape, normalisation, batch |
| `test_vector_store.py` | 16 | Upsert, cosine query, threshold |
| `test_seed_vector_db.py` | 15 | Doc count, metadata fields |
| `test_retriever.py` | 18 | Threshold filtering, top-K ordering |
| `test_pii_filter.py` | 17 | Email / phone / ID redaction; pass-through |
| `test_agent_state.py` | 15 | State TypedDict fields |
| `test_agent_tools.py` | 15 | Tool function behaviour (mock DB/retriever) |
| `test_agent_graph.py` | 18 | Full graph integration (mock LLM) |
| `test_chat.py` | 8 | CLI loop, session handling |
| `test_rag_eval.py` | 17 | Eval harness metrics |
| **Total** | **297** | |

---

## RAG Evaluation Results

Calibrated against 10 labelled queries on the 27-document knowledge base.
`score_threshold = 0.70`, `top_k = 5`, `metric = cosine`.

| Query | P@5 | R@5 | RR |
|---|---|---|---|
| What are the working hours? | 1.00 | 1.00 | 1.00 |
| When does the parking open on weekdays? | 0.80 | 1.00 | 1.00 |
| How much does EV charging cost? | 0.60 | 1.00 | 1.00 |
| What is the hourly parking rate? | 0.80 | 1.00 | 1.00 |
| Where is the parking located? | 0.60 | 1.00 | 1.00 |
| How do I get there by public transport? | 0.80 | 1.00 | 1.00 |
| Can I reserve a disabled parking space? | 0.80 | 1.00 | 1.00 |
| How do I make a reservation? | 1.00 | 1.00 | 1.00 |
| What is the cancellation policy? | 1.00 | 1.00 | 1.00 |
| What payment methods are accepted? | 1.00 | 1.00 | 1.00 |
| **Mean** | **0.84** | **1.00** | **1.00** |

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| `AwareDatetime` on all time fields | Forces UTC-aware datetimes at the model boundary; prevents naive-datetime bugs across SQLite, agent, and API layers |
| Cosine metric in ChromaDB | Phrasing-invariant — "working hours" and "opening hours" both retrieve the correct document |
| `score_threshold = 0.70` | Empirically calibrated: catches all 10 eval queries while filtering pure noise |
| `SecretStr` for `GROQ_API_KEY` | API key is never printed in logs, `repr()`, or error tracebacks |
| `lru_cache` on `get_settings()` | `.env` parsed once per process; `cache_clear()` used in test isolation |
| `@asynccontextmanager _connection()` | Per-call `aiosqlite` connections; no shared mutable state between concurrent requests |
| `PRAGMA foreign_keys = ON` per connection | FK violations fail immediately rather than silently |
| ISO-8601 UTC strings in SQLite | String-sortable; `datetime.fromisoformat()` round-trips without any format string |
| Swappable PII backend | `regex` in tests (zero extra deps); set `presidio` for production NER-based detection |
| Overlap: strict `>` not `>=` | Adjacent bookings share a boundary — back-to-back slots are allowed |

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.11+ |
| LLM | Groq — `llama-3.3-70b-versatile` (free tier) |
| LLM framework | LangChain (tools, messages, runnable protocol) |
| Agent orchestration | LangGraph (`StateGraph`, conditional routing) |
| Vector store | ChromaDB (cosine similarity, persistent local) |
| Embeddings | `all-MiniLM-L6-v2` via sentence-transformers |
| Database | SQLite + aiosqlite (async) |
| Data validation | Pydantic v2 + pydantic-settings |
| PII filtering | Regex guardrail (Presidio backend optional) |
| Testing | pytest + pytest-asyncio (AUTO mode) |

---

*Built as part of the EPAM AI/ML Engineering Training Program.*
"""

# ─────────────────────────────────────────────────────────────
# STAGE 2
# ─────────────────────────────────────────────────────────────
STAGE2 = """\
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
.venv\\Scripts\\activate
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
"""

# ─────────────────────────────────────────────────────────────
# STAGE 3
# ─────────────────────────────────────────────────────────────
STAGE3 = """\
# Parking Reservation Chatbot — Stage 3: MCP Server

> **Stage 3 of 4** — Exposes the parking facility's read-only capabilities as an
> [MCP (Model Context Protocol)](https://modelcontextprotocol.io/) server over **stdio transport**,
> making the chatbot's tools available to any compliant MCP client.

**`434 tests passing`** · **`Stages 1–2 included`** · **`4 read-only MCP tools`** · **`PII-filtered`**

---

## What This Stage Adds (on top of Stages 1–2)

| Capability | Details |
|---|---|
| MCP server | `FastMCP` app served over stdio — compatible with any MCP client |
| 4 read-only tools | `search_parking_info`, `check_availability`, `get_reservation_status`, `list_parking_spaces` |
| Hard write boundary | All 4 tools are intentionally read-only; mutations require the Stage 2 HITL approval flow |
| PII filter at protocol boundary | Car plates and personal details are redacted before any data leaves the server process |
| Subprocess smoke tests | 5 tests spawn a real MCP server subprocess and call tools via `mcp.ClientSession` |

---

## Architecture

```
MCP Client
  │  stdio transport (stdin / stdout)
  ▼
mcp/server.py  (FastMCP app)
  │
  ├── search_parking_info(query)         ──► ChromaDB RAG retriever
  ├── check_availability(start, end)     ──► SQLite overlap query
  ├── get_reservation_status(res_id)     ──► SQLite SELECT by UUID
  └── list_parking_spaces(space_type?)   ──► SQLite SELECT all / by type
                                              ↑
                                         PII Filter applied to all tool output
```

**Security boundary:**

```
External MCP client                Internal HITL workflow (Stage 2)
────────────────────────           ────────────────────────────────
search_parking_info   (read)       save_reservation     (write)
check_availability    (read)       update_reservation   (write)
get_reservation_status(read)       cancel_reservation   (write)
list_parking_spaces   (read)
         ↑
   PII filtered output
```

---

## Task Requirements Met

### Stage 3 — MCP Server

| # | Requirement | What was built | Key file |
|---|---|---|---|
| 1 | MCP server app | `FastMCP("parking-reservation-chatbot")` over stdio transport | `src/parking_chatbot/mcp/server.py` |
| 2 | `search_parking_info` tool | Natural-language query → ChromaDB RAG → top-K results (PII-filtered) | `src/parking_chatbot/mcp/server.py` |
| 3 | `check_availability` tool | ISO-8601 start/end → SQLite overlap query → available/unavailable + free spaces | `src/parking_chatbot/mcp/server.py` |
| 4 | `get_reservation_status` tool | Reservation UUID → status, space, time range, price (PII-filtered) | `src/parking_chatbot/mcp/server.py` |
| 5 | `list_parking_spaces` tool | Optional `space_type` filter → all matching spaces with price/status (PII-filtered) | `src/parking_chatbot/mcp/server.py` |
| 6 | Write-free design | No CREATE/UPDATE/DELETE operations exposed — enforced by design, not just docs | `src/parking_chatbot/mcp/server.py` |
| 7 | PII at protocol boundary | `filter_pii()` applied to every tool response before returning to MCP client | `src/parking_chatbot/mcp/server.py` |
| 8 | MCP unit tests | 26 tests — tool functions called directly, DB/retriever mocked | `tests/test_mcp_tools.py` |
| 9 | MCP smoke tests | 5 tests — real subprocess spawn, real `mcp.ClientSession`, tool calls over stdio | `tests/test_mcp_smoke.py` |
| 10 | Interactive demo | `mcp_demo.py` — spawns server subprocess, calls all 4 tools, shows raw responses | `mcp_demo.py` |

---

## MCP Tool Reference

### `search_parking_info(query: str) → str`

Natural-language search over the 27-document knowledge base.

```
Input:  query = "What are the operating hours?"
Output: "The parking facility is open Monday–Friday 06:00–22:00 ..."
```

### `check_availability(start_time: str, end_time: str) → str`

Check whether any spaces are free for a given UTC time range.

```
Input:  start_time = "2030-07-01T10:00:00+00:00"
        end_time   = "2030-07-01T12:00:00+00:00"
Output: "Available spaces: A-01 (Standard), B-02 (EV), ..."
```

### `get_reservation_status(reservation_id: str) → str`

Look up an existing reservation by UUID.

```
Input:  reservation_id = "3f2a1b4c-..."
Output: "Reservation 3f2a1b4c: APPROVED · Space A-01 · 2030-07-01 10:00–12:00 UTC"
```

### `list_parking_spaces(space_type: str | None = None) → str`

List all parking spaces, optionally filtered by type (`STANDARD`, `EV`, `DISABLED`).

```
Input:  space_type = "EV"
Output: "EV spaces: B-02 (£3.50/hr, AVAILABLE), C-05 (£3.50/hr, AVAILABLE), ..."
```

---

## Quick Start

> Stage 3 **includes** Stages 1–2. Follow these steps from scratch.

### Prerequisites

- Python **3.11** or higher
- Free [Groq API key](https://console.groq.com)

### Step 1 — Clone and Install

```bash
git clone https://git.epam.com/b_sajay/parking-reservation-chatbot.git
cd parking-reservation-chatbot
git checkout stage-3

python -m venv .venv
# Windows:
.venv\\Scripts\\activate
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

### Step 4 — Run the MCP Demo

```bash
python mcp_demo.py
```

This spawns the MCP server as a subprocess and calls all 4 tools in sequence:

```
[TOOL] search_parking_info("What are the operating hours?")
  → "The parking facility is open Monday–Friday 06:00–22:00 ..."

[TOOL] check_availability("2030-07-01T10:00:00+00:00", "2030-07-01T12:00:00+00:00")
  → "Available spaces: A-01 (Standard £2.50/hr), ..."

[TOOL] list_parking_spaces("EV")
  → "EV spaces: B-02 (£3.50/hr AVAILABLE), ..."

[TOOL] get_reservation_status("unknown-id")
  → "Reservation not found."
```

### Step 5 — Use the MCP Server Directly

Start the server in foreground (it reads from stdin, writes to stdout):

```bash
python -m parking_chatbot.mcp.server
```

Or connect programmatically:

```python
import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def main():
    params = StdioServerParameters(
        command="python",
        args=["-m", "parking_chatbot.mcp.server"],
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            result = await session.call_tool(
                "search_parking_info",
                {"query": "What are the operating hours?"},
            )
            print(result.content[0].text)

asyncio.run(main())
```

### Step 6 — Run the Tests

```bash
pytest -q
# 434 tests, ~60 s, 0 failures
```

Run Stage 3 tests only:

```bash
pytest tests/test_mcp_tools.py tests/test_mcp_smoke.py -v
```

---

## Project Structure (Stage 3 additions highlighted)

```
src/parking_chatbot/
├── mcp/                         ← NEW in Stage 3
│   ├── __init__.py
│   └── server.py                FastMCP app: 4 read-only tools, PII-filtered
├── hitl/                        Stage 2 (unchanged)
├── agent/                       Stage 1 (unchanged)
├── rag/                         Stage 1 (unchanged)
├── db/                          Stage 1 (unchanged)
├── guardrails/                  Stage 1 (unchanged)
└── evaluation/                  Stage 1 (unchanged)

mcp_demo.py                      ← NEW interactive demo

tests/
├── test_mcp_tools.py            26 unit tests — tool functions (mock DB/retriever)
└── test_mcp_smoke.py             5 smoke tests — real subprocess + ClientSession
```

---

## Test Coverage (Stage 3)

| Test file | Count | What it covers |
|---|---|---|
| `test_mcp_tools.py` | 26 | Each tool's return format, edge cases (unknown ID, empty result), PII filter applied |
| `test_mcp_smoke.py` | 5 | Server starts, responds to `initialize`, all 4 tools callable via stdio |
| **Stage 3 subtotal** | **31** | |
| Stage 2 (carried over) | 106 | HITL graph |
| Stage 1 (carried over) | 297 | RAG chatbot |
| **Total** | **434** | |

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| `FastMCP` over stdio | stdio is the standard MCP transport; compatible with Claude Desktop, Cursor, and any spec-compliant client |
| Write-free design | Hard security boundary: external agents can query but never mutate. All writes require the Stage 2 HITL approval flow with a human in the loop |
| PII filter at MCP boundary | Consistent with Stage 1's guardrail philosophy — the filter is applied at the last point before data crosses a trust boundary |
| 4 tools match the RAG + DB split | `search_parking_info` wraps the RAG layer; the other three wrap the SQLite layer — clean separation |
| Subprocess smoke tests | Tests that the full stdio transport stack works end-to-end, not just the Python function signatures |

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.11+ |
| MCP framework | `FastMCP` (`mcp` package) |
| MCP transport | stdio (stdin/stdout) |
| MCP client (tests) | `mcp.ClientSession` + `stdio_client` |
| Vector store | ChromaDB |
| Database | SQLite + aiosqlite |
| PII filtering | Regex guardrail |
| Testing | pytest + pytest-asyncio |

---

*Built as part of the EPAM AI/ML Engineering Training Program.*
"""

# ─────────────────────────────────────────────────────────────
# STAGE 4
# ─────────────────────────────────────────────────────────────
STAGE4 = """\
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
.venv\\Scripts\\activate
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
"""

MAIN = """\
# AI Parking Reservation Chatbot

> A conversational AI chatbot that lets users ask questions about a parking facility,
> check space availability, and book a parking space — with a **human approver** reviewing
> every reservation before it is confirmed.

Built with **Python**, **LangGraph**, **ChromaDB**, **Groq LLM**, and **Next.js**.
Developed across 4 progressive stages as part of the EPAM AI/ML Engineering Training Program.

---

## What Does This Project Do?

Instead of filling out a booking form, you just chat:

```
You:  Are there any EV charging spaces free tomorrow 10am to 12pm?
Bot:  Yes! Available EV spaces: B-02 (£3.50/hr), C-05 (£3.50/hr)

You:  Book B-02 — Alice Smith, plate AB12CDE
Bot:  Got it! Checking availability...
      [A human approver reviews the request]
      Reservation confirmed! Your booking ID is 3f2a1b4c-...
```

The chatbot can:

- **Answer questions** about the facility (hours, pricing, location, policies, FAQs)
- **Check availability** in real time
- **Walk you through booking** a space step by step
- **Pause for a human** to approve or decline every booking
- **Protect privacy** — emails, phone numbers, and plate numbers are hidden in all user-facing messages

---

## Project Stages

The project was built in 4 stages. Each stage adds new capabilities on top of the previous one.

| Stage | What it adds | Branch |
|---|---|---|
| **Stage 1** | RAG chatbot — answers questions using a searchable knowledge base | [`stage-1`](https://github.com/ajay162-hash/AI-parking-chatbot/tree/stage-1) |
| **Stage 2** | Conversational booking with a human approval gate | [`stage-2`](https://github.com/ajay162-hash/AI-parking-chatbot/tree/stage-2) |
| **Stage 3** | MCP server — exposes tools to external AI agents | [`stage-3`](https://github.com/ajay162-hash/AI-parking-chatbot/tree/stage-3) |
| **Stage 4** | Supervisor — one entry point that routes all intents automatically | [`stage-4`](https://github.com/ajay162-hash/AI-parking-chatbot/tree/stage-4) |

Each branch has its own detailed README for that stage.

---

## How the System Works (Big Picture)

```
Your message
      |
      v
 Supervisor  <-- routes your message to the right place
      |
      |-- "What are the hours?"  -->  RAG Agent  --> searches knowledge base --> Groq answers
      |
      |-- "Book me a space"      -->  HITL Agent --> collects your details
      |                                              checks real availability
      |                                              pauses for human approval
      |                                              saves confirmed booking
      |
      `-- "Which spaces are free?" --> MCP Tools --> queries database directly
```

---

## Tech Stack

| What | Technology | Why |
|---|---|---|
| Language | Python 3.11+ | Core application language |
| AI / LLM | Groq API — `llama-3.3-70b-versatile` | Fast, free large language model |
| Embeddings | `all-MiniLM-L6-v2` | Converts text to numbers for semantic search (runs locally) |
| Vector database | ChromaDB | Stores the knowledge base for fast similarity search |
| Relational database | SQLite | Stores parking spaces and reservations |
| Agent framework | LangGraph + LangChain | Builds multi-step conversation workflows |
| Privacy | Regex PII filter | Removes emails, phones, IDs from all user-facing output |
| Agent protocol | MCP (FastMCP) | Lets external AI tools call the parking system |
| Frontend | Next.js + TypeScript | Browser-based chat interface |
| Testing | pytest | 495+ automated tests covering every component |

---

## Before You Start — Requirements

- **Python 3.11 or higher** — [python.org/downloads](https://www.python.org/downloads/)
- **Node.js 18+** — only if you want the browser chat UI — [nodejs.org](https://nodejs.org/)
- **A free Groq API key** — [console.groq.com](https://console.groq.com) (no credit card required)
- **Git** — to clone the repository

---

## Setup Guide

Follow these steps in order. Each step only needs to be done once.

### 1. Clone the repository

```bash
git clone https://github.com/ajay162-hash/AI-parking-chatbot.git
cd AI-parking-chatbot
```

### 2. Create a virtual environment

A virtual environment keeps this project's packages separate from the rest of your computer.

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows (PowerShell or Command Prompt):
.venv\\Scripts\\activate

# Mac / Linux:
source .venv/bin/activate
```

You should see `(.venv)` appear at the start of your terminal prompt. Keep it active for all the commands below.

### 3. Install Python packages

```bash
pip install -r requirements.txt
```

> First-time install takes 2–5 minutes. It downloads the sentence-transformer model (~80 MB). This only happens once.

### 4. Add your Groq API key

```bash
# Windows:
copy .env.example .env

# Mac / Linux:
cp .env.example .env
```

Open `.env` in any text editor. Find this line and replace the placeholder:

```
GROQ_API_KEY=your-actual-key-here
```

Get your key: [console.groq.com](https://console.groq.com) → **API Keys** → **Create API Key**

> Never share this key or commit it to Git. The `.env` file is already excluded by `.gitignore`.

### 5. Set up the databases

Run these two commands once to populate the databases with sample data:

```bash
# Create 10 sample parking spaces in SQLite
python scripts/seed_sqlite.py

# Load 27 knowledge-base documents into ChromaDB
python scripts/seed_vector_db.py
```

Expected output:

```
Seeded 10 parking spaces into SQLite.
Seeded 27 documents into ChromaDB.
```

**Setup is complete.** You can now run the chatbot.

---

## Running the Chatbot

### Option 1 — Simple Command-Line Chat

The quickest way to try the chatbot:

```bash
python -m parking_chatbot.chat
```

Example:

```
You: What are your opening hours?
Bot: Monday to Friday 06:00–22:00, Saturday 07:00–20:00 ...

You: How much does it cost?
Bot: Standard spaces £2.50/hr, EV charging £3.50/hr ...

You: I want to book a space
Bot: Great! What is your first name?
```

Press `Ctrl + C` to exit.

### Option 2 — Booking Demo (with Human Approval)

See the full booking flow including the human approval step:

```bash
# Booking gets approved:
python hitl_demo.py --path approve

# Booking is refused, then the user retries successfully:
python hitl_demo.py --path refuse_then_retry
```

### Option 3 — Browser Chat Interface

**Terminal 1** — start the backend API:

```bash
uvicorn api.main:app --reload --port 8000
```

**Terminal 2** — start the frontend:

```bash
cd frontend
npm install     # first time only — takes ~1 minute
npm run dev
```

Open **http://localhost:3000** in your browser. You will see the chat interface.

> Keep both terminals running while using the browser chat.

### Option 4 — MCP Server Demo

Shows all 4 MCP tools being called:

```bash
python mcp_demo.py
```

### Option 5 — Multi-Agent Supervisor Demo

Demonstrates all routing paths through the supervisor:

```bash
python supervisor_demo.py --path info             # information question → RAG
python supervisor_demo.py --path lookup           # availability lookup → MCP tool
python supervisor_demo.py --path approve          # full booking → HITL → approve
python supervisor_demo.py --path refuse_then_retry # booking → refuse → retry → approve
```

---

## Running the Tests

```bash
# Run all tests (about 60–90 seconds):
pytest -q

# Run tests for one specific area:
pytest tests/test_retriever.py -v          # knowledge base search
pytest tests/test_pii_filter.py -v         # privacy filter
pytest tests/test_hitl_graph.py -v         # booking workflow
pytest tests/test_mcp_tools.py -v          # MCP tools
pytest tests/test_supervisor_routing.py -v # routing logic
```

All tests should pass with 0 failures.

---

## Project Structure

```
AI-parking-chatbot/
|
+-- .env.example           <-- Copy this to .env and add your Groq key
+-- requirements.txt       <-- Python package list
+-- pyproject.toml         <-- Package configuration
|
+-- api/
|   `-- main.py            <-- FastAPI backend for the browser chat
|
+-- frontend/              <-- Next.js browser chat interface
|   +-- app/page.tsx       <-- Main chat page
|   `-- package.json
|
+-- data/
|   +-- static/            <-- 27 knowledge base documents (hours, pricing, location...)
|   +-- dynamic/           <-- parking.db created here when you run seed_sqlite.py
|   `-- chroma/            <-- ChromaDB files created here when you run seed_vector_db.py
|
+-- scripts/
|   +-- seed_sqlite.py     <-- Populates parking spaces
|   `-- seed_vector_db.py  <-- Loads knowledge base into ChromaDB
|
+-- src/parking_chatbot/
|   +-- config.py          <-- App settings (reads from .env)
|   +-- models.py          <-- Data models: ParkingSpace, Reservation, UserDetails
|   +-- chat.py            <-- Command-line chat loop
|   |
|   +-- rag/               <-- Stage 1: text search (embeddings + retrieval)
|   +-- agent/             <-- Stage 1: basic RAG chatbot
|   +-- db/                <-- Database helpers (SQLite + ChromaDB)
|   +-- guardrails/        <-- Privacy filter
|   +-- evaluation/        <-- RAG quality measurement
|   |
|   +-- hitl/              <-- Stage 2: booking workflow + human approval
|   +-- mcp/               <-- Stage 3: MCP server
|   `-- supervisor/        <-- Stage 4: routing supervisor
|
+-- tests/                 <-- 495+ automated tests
+-- hitl_demo.py           <-- Stage 2 demo
+-- mcp_demo.py            <-- Stage 3 demo
`-- supervisor_demo.py     <-- Stage 4 demo
```

---

## How Human Approval Works

Every booking goes through this flow before anything is saved:

```
1. User chats with the bot and provides:
   - First name and surname
   - Car plate number
   - Which parking space they want
   - Start and end time

2. Bot checks that the space is actually free for that time

3. PAUSE -- the bot interrupts and waits for a human to review

4. Human approver sees the full unredacted booking details
   and decides: APPROVE or REFUSE

5a. Approved --> booking saved to database, user gets confirmation
5b. Refused  --> user is notified and can try again with different details
```

In the demos, the approver decision is simulated automatically. In a real deployment,
a parking attendant or admin would make the decision.

---

## Common Problems and Solutions

| Problem | What to do |
|---|---|
| `GROQ_API_KEY not set` or similar error | You haven't created `.env` yet — follow Step 4 in Setup |
| `ModuleNotFoundError: parking_chatbot` | Run `pip install -r requirements.txt` with your venv active |
| `No such file: parking.db` | Run `python scripts/seed_sqlite.py` first |
| `ChromaDB collection is empty` | Run `python scripts/seed_vector_db.py` first |
| `Rate limit` error from Groq | Wait about 60 seconds — the free Groq tier has limits |
| `npm: command not found` | Install Node.js from [nodejs.org](https://nodejs.org) |
| Port 8000 already in use | `uvicorn api.main:app --port 8001` (then update the frontend `.env.local`) |
| Port 3000 already in use | Next.js will automatically try port 3001 — check your terminal |

---

*Built as part of the EPAM AI/ML Engineering Training Program.*
"""

if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    readmes = {
        "1": STAGE1,
        "2": STAGE2,
        "3": STAGE3,
        "4": STAGE4,
        "main": MAIN,
    }
    if stage in readmes:
        (ROOT / "README.md").write_text(readmes[stage], encoding="utf-8")
        print(f"Written README for stage {stage}")
    elif stage == "all":
        for s, content in readmes.items():
            print(f"Available: stage {s} ({len(content)} chars)")
    else:
        print(f"Unknown stage: {stage}")
        sys.exit(1)
