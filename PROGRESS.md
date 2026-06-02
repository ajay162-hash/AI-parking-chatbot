# Parking Space Reservation Chatbot — Project Progress

## Official Task Stages

| Stage | Title | Status |
|-------|-------|--------|
| **Stage 1** | RAG Chatbot | 🔄 In progress (Milestone 3 of 4) |
| **Stage 2** | Human-in-the-Loop Agent | ⏳ Not started |
| **Stage 3** | MCP Server | ⏳ Not started |
| **Stage 4** | LangGraph Orchestration | ⏳ Not started |

> **Note:** "Milestone 1–4" in this repo maps exclusively to **Stage 1** (RAG Chatbot).  
> Stages 2–4 are separate work packages to be tackled after Stage 1 is complete.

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

## Milestone 3 — Agent & Tools

- [ ] `src/parking_chatbot/guardrails/pii_filter.py` — swappable PII filter (regex + Presidio)
- [ ] `src/parking_chatbot/agent/state.py` — LangGraph `AgentState` TypedDict  
- [ ] `src/parking_chatbot/agent/tools.py` — RAG search, availability check, save reservation  
- [ ] `src/parking_chatbot/agent/nodes.py` — LangGraph node functions  
- [ ] `src/parking_chatbot/agent/graph.py` — StateGraph assembly + compilation  
- [ ] `src/parking_chatbot/chat.py` — CLI conversation loop  
- [ ] `src/parking_chatbot/evaluation/rag_eval.py` — Recall@K, Precision@K, latency report  

## Milestone 4 — Polish & Integration Tests

- [ ] End-to-end integration tests  

---

## Repository Layout (current)

```
parking-reservation-chatbot/
├── .env.example                    ← copy to .env, add GROQ_API_KEY
├── .gitignore
├── pyproject.toml                  ← src layout, pytest asyncio_mode=auto
├── requirements.txt
├── PROGRESS.md                     ← this file
│
├── data/
│   ├── static/                     ← JSON knowledge files (Milestone 2)
│   ├── dynamic/                    ← parking.db created at runtime
│   └── chroma/                     ← ChromaDB persistence (Milestone 2)
│
├── src/parking_chatbot/
│   ├── config.py                   ✅ done
│   ├── models.py                   ✅ done
│   ├── db/
│   │   ├── sqlite_db.py            ✅ done
│   │   └── vector_store.py         ⏳ Milestone 2
│   ├── rag/
│   │   ├── embeddings.py           ⏳ Milestone 2
│   │   └── retriever.py            ⏳ Milestone 2
│   ├── agent/                      ⏳ Milestone 3
│   ├── guardrails/                 ⏳ Milestone 4
│   └── evaluation/                 ⏳ Milestone 2
│
├── tests/
│   ├── conftest.py
│   ├── test_config.py              ✅ 27 tests
│   ├── test_models.py              ✅ 55 tests
│   ├── test_sqlite_db.py           ✅ 32 tests
│   └── test_seed_sqlite.py         ✅ 29 tests
│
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
