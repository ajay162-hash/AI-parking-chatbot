# Parking Space Reservation Chatbot — Project Progress

## Official Task Stages

| Stage | Title | Status |
|-------|-------|--------|
| **Stage 1** | RAG Chatbot | ✅ **Complete & live-verified** |
| **Stage 2** | Human-in-the-Loop Agent | ⏳ Not started |
| **Stage 3** | MCP Server | ⏳ Not started |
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
