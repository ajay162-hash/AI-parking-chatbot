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
.venv\Scripts\activate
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
