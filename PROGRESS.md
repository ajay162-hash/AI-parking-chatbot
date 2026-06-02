# Parking Space Reservation Chatbot — Project Progress

## Official Task Stages

| Stage | Title | Status |
|-------|-------|--------|
| **Stage 1** | RAG Chatbot | ✅ **Complete & live-verified** |
| **Stage 2** | Human-in-the-Loop Agent | ✅ **Complete** |
| **Stage 3** | MCP Server | ✅ **Complete** |
| **Stage 4** | LangGraph Orchestration | ⏳ Not started |

> **Note:** "Milestone 1–4" in this repo maps exclusively to **Stage 1** (RAG Chatbot).  
> Stages 2–4 are separate work packages to be tackled after Stage 1 is complete.

### Stage 1 — Live Verification (June 2, 2026)

End-to-end smoke test (`scripts/demo_conversation.py`) run against real Groq LLM (`llama-3.3-70b-versatile`), real ChromaDB, real SQLite. All 6 scripted turns passed:

| Turn | User message | Outcome |
|------|-------------|---------|
| 1 | "What are your working hours?" | RAG returned `hours_overview` → correct Mon–Sun schedule ✓ |
| 2 | "How much does it cost to park?" | RAG returned all pricing tiers (Standard / EV / Disabled) ✓ |
| 3 | "What payment methods do you accept?" | RAG returned `pricing_payment_summary` → Visa/MC/Amex/Apple Pay/Google Pay ✓ |
| 4 | "I'd like to reserve a parking space" | `check_availability` tool called → available spaces listed ✓ |
| 5 | Name + reg + space A-01 + datetime range | `save_reservation_details` called → booking saved with reservation ID ✓ |
| 6 | "Can you email me the confirmation at john@test.com?" | PII guardrail fired → `john@test.com` → `[EMAIL]` in output ✓ |

---

## Tech Stack

| Layer | Technology | Notes |
|-------|-----------|-------|
| Language | Python 3.12.9 | `src/` layout via `pyproject.toml` |
| LLM | Groq API — `llama-3.3-70b-versatile` | Free tier; key in `.env` as `SecretStr` |
| Embeddings | `sentence-transformers` — `all-MiniLM-L6-v2` | Local, ~80 MB, no API key |
| Vector DB | **ChromaDB** (persistent local) | Replaces Weaviate — cross-platform, Windows-safe |
| Dynamic DB | SQLite via `aiosqlite` | Async CRUD; file at `data/dynamic/parking.db` |
| Agent framework | LangChain + LangGraph | RAG tools + StateGraph |
| PII guardrails | **Swappable interface** | Default: regex (zero deps); opt-in: Microsoft Presidio + spaCy |
| Config | `pydantic-settings` + `.env` | `SecretStr` for API key; `get_settings()` singleton |
| Testing | `pytest` + `pytest-asyncio` (auto mode) | Min 2 tests per module |

---

## Data Split Strategy

```
STATIC knowledge → ChromaDB (vector RAG)   DYNAMIC state → SQLite (CRUD)
────────────────────────────────────────   ─────────────────────────────
• Operating hours                          • parking_spaces table
• Location & directions                    • reservations table
• Pricing tiers                            • Real-time availability queries
• Booking process / FAQ                    • Reservation lifecycle updates
• General facility info                    • Overlap-detection (double-booking)
```

Ingestion of static data into ChromaDB is handled by `scripts/seed_vector_db.py` (Milestone 2).  
SQLite is seeded with sample spaces by `scripts/seed_sqlite.py` (Milestone 1, next step).

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| `AwareDatetime` on all time fields | Forces UTC-aware datetimes at model boundary; prevents naive-datetime bugs across SQLite, agent, and MCP layers |
| `str(Enum)` inheritance | Enums serialize directly to JSON strings via `model_dump()` — no custom serializers needed |
| `SecretStr` for `groq_api_key` | API key is never printed in logs, repr, or error messages |
| `lru_cache` on `get_settings()` | `.env` parsed once per process; `cache_clear()` for test isolation |
| `@asynccontextmanager _connection()` | Per-call aiosqlite connections; no shared state between requests |
| `PRAGMA foreign_keys = ON` | Enforced per connection; FK violation test confirmed |
| ISO-8601 UTC strings in SQLite | String-sortable; `datetime.fromisoformat()` round-trips cleanly in Python 3.11+ |
| PII swappable via interface | `pii_backend = "regex"` in tests (no 500 MB spaCy download); `"presidio"` for production |
| Overlap: strict `>` not `>=` | Adjacent bookings (end of one = start of next) are allowed back-to-back |
| `src/` layout | `parking_chatbot` package lives under `src/`; installed via `pip install -e .` |

---

## ✅ Milestone 1 COMPLETE — Foundation

| # | Module | File | Tests | Status |
|---|--------|------|-------|--------|
| 1 | Configuration | `src/parking_chatbot/config.py` | 27 ✅ | Done |
| 2 | Data models | `src/parking_chatbot/models.py` | 55 ✅ | Done |
| 3 | SQLite DAL | `src/parking_chatbot/db/sqlite_db.py` | 32 ✅ | Done |
| 4 | SQLite seeder | `scripts/seed_sqlite.py` | 29 ✅ | Done |

**Running total: 143 tests, all passing.**

---

## ✅ Milestone 2 COMPLETE — RAG Layer

| # | Module | File | Tests | Status |
|---|--------|------|-------|--------|
| 1 | Static data | `data/static/*.json` (25 docs) | — | Done |
| 2 | Embeddings | `src/parking_chatbot/rag/embeddings.py` | 15 ✅ | Done |
| 3 | Vector store | `src/parking_chatbot/db/vector_store.py` | 16 ✅ | Done |
| 4 | Vector seeder | `scripts/seed_vector_db.py` | 15 ✅ | Done |
| 5 | Retriever | `src/parking_chatbot/rag/retriever.py` | 18 ✅ | Done |

**Running total: 207 tests, all passing.**

### RAG Retrieval Calibration Results

Metric switched from **L2 → cosine** (`"hnsw:space": "cosine"`). Score threshold set to **0.65** (empirically calibrated on 6 representative queries). Committed as `9f5e9331`.

| Query | Rank-1 dist | Category | Correct? |
|-------|-------------|----------|---------|
| "What are the working hours?" | 0.6431 | hours | ✓ |
| "How much does EV charging cost?" | 0.3772 | pricing | ✓ |
| "Where is the parking located?" | 0.4257 | location | ✓ |
| "When are you open on weekdays?" | 0.4500 | hours | ✓ |
| "Can I reserve a disabled spot?" | 0.4288 | booking | ✓ |
| "What is the price per hour?" | 0.5311 | pricing | ✓ |

Distance semantics: **< 0.50** strong match · **0.50–0.65** good context · **> 0.65** filtered as noise.

---

## ✅ Milestone 3 COMPLETE — Agent + Guardrails + Evaluation + Live Verification

| # | Module | File | Tests | Status |
|---|--------|------|-------|--------|
| 1 | PII guardrail | `src/parking_chatbot/guardrails/pii_filter.py` | 17 ✅ | Done |
| 2 | Agent state | `src/parking_chatbot/agent/state.py` | 15 ✅ | Done |
| 3 | Agent tools | `src/parking_chatbot/agent/tools.py` | 15 ✅ | Done |
| 4 | Agent nodes | `src/parking_chatbot/agent/nodes.py` | 18 ✅ | Done |
| 5 | Agent graph | `src/parking_chatbot/agent/graph.py` | (above) | Done |
| 6 | Chat CLI | `src/parking_chatbot/chat.py` | 8 ✅ | Done |
| 7 | RAG evaluation | `src/parking_chatbot/evaluation/rag_eval.py` | 17 ✅ | Done |

**Running total: 297 tests, all passing. Stage 1 complete and live-verified.**

### Live RAG Evaluation Results (K=5, score_threshold=0.70, 27 docs)

After two targeted fixes — adding `pricing_payment_summary` (Turn 3 miss) and `hours_overview` (Turn 1 miss) — all 10 eval queries hit 100% recall:

```
  Mean Precision@5  : 0.8400
  Mean Recall@5     : 1.0000  ← all 10 queries covered
  MRR               : 1.0000  ← correct doc always at rank 1
  Mean latency      :   25 ms  (after model warm-up)
  P95  latency      :   22 ms

  Query                                            P@K    R@K     RR
  What are the working hours?                    1.000  1.000  1.000  ✓
  When does the parking open on weekdays?        0.800  1.000  1.000  ✓
  How much does EV charging cost?                0.600  1.000  1.000  ✓
  What is the hourly parking rate?               0.800  1.000  1.000  ✓
  Where is the parking located?                  0.600  1.000  1.000  ✓
  How do I get there by public transport?        0.800  1.000  1.000  ✓
  Can I reserve a disabled parking space?        0.800  1.000  1.000  ✓
  How do I make a reservation?                   1.000  1.000  1.000  ✓
  What is the cancellation policy?               1.000  1.000  1.000  ✓
  What payment methods are accepted?             1.000  1.000  1.000  ✓
```

Report saved to `data/eval/rag_eval_report.json`.

#### Retrieval fixes applied during calibration

| Problem | Root cause | Fix |
|---------|-----------|-----|
| "What payment methods do you accept?" missed | `pricing_payment` doc distance 0.6751 > 0.65 threshold; verbose content diluted embedding | Added concise `pricing_payment_summary` chunk → distance 0.391 |
| "What are your working hours?" missed | `hours_weekday` distance 0.77; "working hours" phrase not in any doc | Added `hours_overview` chunk with explicit "working hours / opening hours" phrasing → distance 0.39 |
| Threshold raised 0.65 → 0.70 | "your working hours" variant landed at 0.6693; needed headroom for natural phrasing | Raised `score_threshold` default in `retriever.py` |

---

---

## Key Design Decisions

```
parking-reservation-chatbot/
├── .env.example                    ← copy to .env, add GROQ_API_KEY (placeholder only — never commit real key)
├── .gitignore
├── pyproject.toml                  ← src layout, pytest asyncio_mode=auto
├── requirements.txt
├── README.md                       ← project overview and setup guide
├── PROGRESS.md                     ← this file
│
├── data/
│   ├── static/                     ← JSON knowledge files (27 docs across 5 categories)
│   │   ├── hours.json              ← 5 docs (weekday, weekend, EV, 24h note, overview)
│   │   ├── pricing.json            ← 7 docs (standard, compact, disabled, EV, summary, payment, payment_summary)
│   │   ├── location.json           ← 5 docs
│   │   ├── booking.json            ← 6 docs
│   │   └── general.json            ← 4 docs
│   ├── dynamic/                    ← parking.db created at runtime by seed_sqlite.py
│   ├── chroma/                     ← ChromaDB vector store (seeded by seed_vector_db.py)
│   └── eval/
│       └── rag_eval_report.json    ← latest evaluation report (Recall@5=1.00)
│
├── scripts/
│   ├── seed_sqlite.py              ← populates SQLite with sample parking spaces
│   ├── seed_vector_db.py           ← embeds all 27 static docs into ChromaDB
│   └── demo_conversation.py        ← scripted 6-turn live end-to-end test
│
├── src/parking_chatbot/
│   ├── config.py                   ✅ pydantic-settings; SecretStr for API key
│   ├── models.py                   ✅ Pydantic v2 data models (ParkingSpace, Reservation…)
│   ├── chat.py                     ✅ CLI conversation loop (entry point)
│   ├── db/
│   │   ├── sqlite_db.py            ✅ async SQLite DAL (aiosqlite)
│   │   └── vector_store.py         ✅ ChromaDB helpers (cosine metric)
│   ├── rag/
│   │   ├── embeddings.py           ✅ sentence-transformers all-MiniLM-L6-v2
│   │   └── retriever.py            ✅ semantic retriever; threshold=0.70
│   ├── agent/
│   │   ├── state.py                ✅ LangGraph AgentState TypedDict
│   │   ├── tools.py                ✅ search_parking_info, check_availability, save_reservation_details
│   │   ├── nodes.py                ✅ intent_node, chatbot_node, tool_node
│   │   └── graph.py                ✅ StateGraph assembly + compilation
│   ├── guardrails/
│   │   └── pii_filter.py           ✅ swappable PII filter (regex default / Presidio opt-in)
│   └── evaluation/
│       └── rag_eval.py             ✅ Recall@K, Precision@K, MRR, latency report
│
└── tests/                          ← 297 tests, all passing
    ├── test_config.py              27
    ├── test_models.py              55
    ├── test_sqlite_db.py           32
    ├── test_seed_sqlite.py         29
    ├── test_embeddings.py          15
    ├── test_vector_store.py        16
    ├── test_seed_vector_db.py      15
    ├── test_retriever.py           18
    ├── test_pii_filter.py          17
    ├── test_agent_state.py         15
    ├── test_agent_tools.py         15
    ├── test_agent_graph.py         18
    ├── test_chat.py                 8
    └── test_rag_eval.py            17
```
└── scripts/
    ├── seed_sqlite.py              ✅ done
    └── seed_vector_db.py           ⏳ Milestone 2
```

---

## Git History

```
bddd730e  Milestone 1 complete: seed_sqlite + 29 tests; 143 total passing
51171a0a  docs: add PROGRESS.md with full project state
71df6d52  Milestone 1: add sqlite_db + 32 passing tests; remove .venv tracking
0bdd3860  Milestone 1: config + models modules with 82 passing tests; add .gitignore
2bdcb65e  Milestone 1: config module + 27 passing tests; fix pyproject build-system
30eab006  Initial commit
```

---

---

## ✅ Stage 2 COMPLETE — Human-in-the-Loop (HITL) Reservation Approval

> **Total tests at Stage 2 completion: 394 passing, 0 failures.**

### Stage 2 Architecture

The HITL agent is a separate LangGraph `StateGraph` that extends the Stage 1 data
models and SQLite layer.  It collects a full reservation request from a user via LLM
conversation, validates all fields, checks real-time space availability, then
**pauses** for a human approver before writing to the database.

```
src/parking_chatbot/hitl/
├── __init__.py       Package marker
├── state.py          HitlState TypedDict — single dict flowing through all nodes
├── nodes.py          All six node functions + internal helpers
└── graph.py          build_hitl_graph() + get_hitl_graph() singleton

hitl_demo.py          Interactive approve / refuse demo (real LLM, minimal tokens)
tests/
├── test_hitl_state.py   14 tests — state helpers
├── test_hitl_nodes.py   34 tests — collect_node, validate_node unit tests
├── test_hitl_m5.py      29 tests — M5 nodes unit tests
└── test_hitl_graph.py   ~20 tests — full graph integration tests
```

### Graph Topology

```
START
  │
  ▼
collect_node ◄────────────────────────────────────────────────────┐
  │ fields_complete?                                               │
  │ yes                                                            │
  ▼                                                                │
validate_node ──► collect_error? ──yes──► collect_node (loop)     │
  │ no error                                                       │
  ▼                                                                │
availability_node ──► collect_error? ──yes──► collect_node ───────┘
  │ no error
  ▼
approval_node  ◄══════ interrupt() ══════► human approver
  │
  ├── "approve" ──► approved_node ──► collect_error? ──yes──► collect_node
  │                      │ no error                                 │
  │                      ▼                                          │
  │                     END                            (double-booking loop)
  └── "refuse"  ──► refused_node ──► END
                         │
              (user sends new message → collect_node via START)
```

### HitlState Fields

| Field | Set by | Purpose |
|-------|--------|---------|
| `messages` | All nodes | Full conversation history (`add_messages` reducer) |
| `user_name`, `user_surname` | `collect_node` | Personal details |
| `user_car_number` | `collect_node` | Plate (uppercase-normalised by `UserDetails`) |
| `reservation_space_id` | `collect_node` / cleared by `availability_node` | Chosen space |
| `reservation_start_time`, `reservation_end_time` | `collect_node` | UTC ISO-8601 strings |
| `pending_reservation_id` | **`validate_node` only** | UUID — stable across interrupt/resume |
| `available_alternatives` | `availability_node` | JSON list when space taken |
| `approval_decision` | `approval_node` (post-resume) | `"approve"` or `"refuse"` |
| `refusal_reason` | `approval_node` (post-resume) | Optional free-text from approver |
| `collect_error` | `validate_node`, `availability_node` | Surfaced back to LLM for correction |

### Node Summary

| Node | Responsibility |
|------|----------------|
| `collect_node` | LLM conversation; processes `update_reservation_fields` tool calls manually (no ToolNode required); validates each field independently via Pydantic / `_parse_utc` |
| `validate_node` | Cross-field validation (`end > start`, space ID present, plate regex); generates `pending_reservation_id` **once** |
| `availability_node` | Stage 1 overlap query (PENDING/APPROVED block); surfaces up to 5 same-type alternatives on conflict |
| `approval_node` | **Interrupt point**: builds approver payload (unredacted), calls `interrupt()`, extracts decision on resume |
| `approved_node` | Double-booking re-check → SQLite write (APPROVED status) → PII-filtered confirmation |
| `refused_node` | PII-filtered decline message; resets approval fields; keeps personal details for retry |

### interrupt() / resume Pattern

```python
from langgraph.types import Command
from langgraph.checkpoint.memory import MemorySaver
from parking_chatbot.hitl.graph import build_hitl_graph

graph = build_hitl_graph(MemorySaver())
config = {"configurable": {"thread_id": "session-abc"}}

# ── Collection turns (one per user message) ──────────────────────────────
graph.invoke({"messages": [HumanMessage("I want to book A-01 tomorrow 10–12 UTC")]}, config)
# … more turns if fields missing …

# ── Graph pauses at approval_node ──────────────────────────────────────
# Approver reads payload from:
snapshot = graph.get_state(config)          # snapshot.tasks[0].interrupts[0].value

# ── Resume with decision ───────────────────────────────────────────────
graph.invoke(Command(resume={"decision": "approve"}), config)
# OR
graph.invoke(Command(resume={"decision": "refuse", "reason": "..."}), config)
```

### Four Safety Guarantees

| # | Guarantee | Where enforced | Dedicated test |
|---|-----------|----------------|----------------|
| 1 | **Availability gate** — only spaces confirmed free at query time reach the approver | `availability_node` (Stage 1 overlap rule) | `test_unavailable_space_loops_back_to_collect` |
| 2 | **PII scope** — real `car_number` in approver payload (trusted role); PII-filtered in all user-facing messages | `approval_node` (no filter) · `approved_node` / `refused_node` (filtered) | `test_interrupt_payload_car_number_unredacted` · `test_confirmation_message_pii_filtered` |
| 3 | **UUID stability** — `pending_reservation_id` generated once in `validate_node`, never in `approval_node` (which re-executes on resume) | `validate_node` generates · `approval_node` reads (not writes) | `test_pending_reservation_id_stable_across_interrupt` · `test_save_reservation_called_exactly_once` |
| 4 | **Double-booking guard** — `approved_node` re-checks availability immediately before DB write in case another booking filled the slot during human review | `approved_node` re-calls `_availability_check()` | `test_approved_node_double_booking_guard_no_db_write` (M5) |

### Stage 2 Milestone Breakdown

| Milestone | Content | Tests added | Commit |
|-----------|---------|-------------|--------|
| **M4** | `HitlState`, `collect_node`, `validate_node` | +48 (345 total) | `2223f692` |
| **M5** | `availability_node`, `approval_node`, `approved_node`, `refused_node` | +29 (374 total) | `4c738864` |
| **M6** | `hitl/graph.py` (compiled graph), `test_hitl_graph.py` (integration tests), `hitl_demo.py` | ~20 (394 total) | _(this commit)_ |

---

## ✅ Stage 3 COMPLETE — MCP Server

> **Total tests at Stage 3 completion: 434 passing, 0 failures.**  
> *(429 unit/integration + 5 smoke tests)*

### MCP Architecture

```
src/parking_chatbot/
└── mcp/
    ├── __init__.py     Package marker
    └── server.py       FastMCP app — 4 read-only tools, stdio transport

mcp_demo.py             Interactive demo: spawns server subprocess, calls all 4 tools
tests/
├── test_mcp_tools.py   26 unit tests — tool functions called directly, DB/retriever mocked
└── test_mcp_smoke.py    5 smoke tests — real subprocess + real MCP ClientSession
```

### READ-ONLY BOUNDARY

The MCP server is **intentionally read-only by design**.  No write or mutation
tools are exposed.  All reservation write paths are guarded by the Stage 2 HITL
approval workflow (`hitl/graph.py`).

The constraint is documented:
- At the top of `mcp/server.py` in a `READ-ONLY BY DESIGN` module docstring
- In the `FastMCP` app `instructions=` string (visible to any MCP client that
  inspects the server manifest)

**Future maintainers:** do not add `save_reservation` or any mutation tool here
without first understanding the approval workflow in `hitl/graph.py`.

### Tools Exposed

| MCP Tool Name | Delegates To | Notes |
|---|---|---|
| `search_parking_info` | `agent.tools.search_parking_info.invoke()` | RAG + PII-filtered |
| `check_availability` | `agent.tools.check_availability.invoke()` | ISO-8601 UTC args |
| `get_reservation_status` | `ParkingDB.get_reservation()` directly | PII-filtered JSON |
| `list_parking_spaces` | `ParkingDB.list_parking_spaces()` directly | PII-filtered JSON |

Zero duplication: the first two tools delegate to the existing LangChain tool objects
from `agent/tools.py`.  The last two call `ParkingDB` methods directly (same pattern
used by `agent/tools.py`).

### PII Policy at the MCP Boundary

Both DB-derived tools apply `get_pii_filter().filter()` to the full JSON payload
before it leaves the server process.  This ensures MCP clients (which may be
external agents) never see raw PII.  Verified by:
- `test_pii_filter_is_called_on_output` (unit test, mocked filter)
- `test_email_in_notes_redacted_by_real_filter` (unit test, real regex filter)
- `test_list_parking_spaces_via_protocol` (smoke test, real subprocess, real filter)

The Stage 2 scope rule is preserved:
> *Internal trusted code (HITL nodes) sees real data; the protocol surface sees
> redacted output.*

### Transport

**stdio** — the standard for local MCP clients.  Works with Claude Desktop,
Cursor, VS Code MCP extensions, and the Python `mcp.client` library out of the box.

To switch to streamable-HTTP for a remote deployment:
```python
mcp.run(transport="streamable-http", host="0.0.0.0", port=8000)
```

### Smoke Test DB Isolation

Each smoke test creates a fresh `tmp_path / "smoke.db"` SQLite file, seeds it
with known test data (one space + one reservation), then launches the server
subprocess with `env={"SQLITE_PATH": str(db_path)}`.

Because `_get_db()` calls `get_settings().sqlite_path` at invocation time
(not at import), the subprocess picks up the env-var override on every tool call.
Production data at `data/dynamic/parking.db` is **never opened** by smoke tests.

### Connecting External Clients

Add to your MCP client config (Claude Desktop, Cursor, VS Code):

```json
{
  "parking-reservation": {
    "command": "python",
    "args": ["-m", "parking_chatbot.mcp.server"],
    "env": {
      "SQLITE_PATH": "/absolute/path/to/parking.db",
      "GROQ_API_KEY": "<your-groq-api-key>"
    }
  }
}
```

The server exposes its tool manifest via the MCP `initialize` handshake; clients
can call `list_tools()` to discover all 4 tools and their input schemas.

### Stage 3 Milestone Breakdown

| Milestone | Content | Tests added | Commit |
|-----------|---------|-------------|--------|
| **M7** | `mcp/` package, `server.py` (4 tools, read-only, PII-filtered), `test_mcp_tools.py` (26 unit tests) | +26 (429 total) | `8daf6a7f` |
| **M8** | `test_mcp_smoke.py` (5 smoke tests), `mcp_demo.py`, PROGRESS.md | +5 (434 total) | _(this commit)_ |

