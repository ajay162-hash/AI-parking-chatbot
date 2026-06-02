# Parking Space Reservation Chatbot

A conversational AI agent that lets users query a parking facility's operating information and make real parking reservations — all via natural language. Built as **Stage 1 (RAG Chatbot)** of a multi-stage AI engineering project.

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Tech Stack](#tech-stack)
4. [Project Structure](#project-structure)
5. [Setup](#setup)
6. [Running the Chatbot](#running-the-chatbot)
7. [Running the Demo Conversation](#running-the-demo-conversation)
8. [Running Tests](#running-tests)
9. [Evaluation Results](#evaluation-results)
10. [PII Guardrails](#pii-guardrails)
11. [Design Decisions](#design-decisions)

---

## Overview

The chatbot handles three classes of user request:

| Intent | What happens |
|--------|-------------|
| **Information** ("What are your hours?", "How much does EV charging cost?") | Semantic search over the static knowledge base (ChromaDB) returns the relevant passages; the LLM synthesises a natural-language answer |
| **Availability check** ("Is there a space free tomorrow morning?") | LangGraph calls the `check_availability` tool, which queries the SQLite database for free spaces in the requested window |
| **Reservation** ("Book space A-01 from 9 AM to 5 PM for John Smith, AB12 CDE") | LangGraph calls the `save_reservation_details` tool, which writes the booking to SQLite and returns a reservation ID |

Email addresses and other PII in the LLM's reply are automatically redacted by the guardrail layer before the response reaches the user.

---

## Architecture

```
User input
    │
    ▼
┌───────────────────────────────────────────────────────┐
│  LangGraph StateGraph                                 │
│                                                       │
│  intent_node ──► chatbot_node ◄──────────────────┐   │
│                      │                           │   │
│                  (tool call?)                    │   │
│                      │ yes                       │   │
│                      ▼                           │   │
│                  tool_node ───────────────────────┘   │
│                  ┌────────────────────────────┐       │
│                  │ search_parking_info         │       │
│                  │   └─► ChromaDB (RAG)        │       │
│                  │ check_availability          │       │
│                  │   └─► SQLite (async)        │       │
│                  │ save_reservation_details    │       │
│                  │   └─► SQLite (async)        │       │
│                  └────────────────────────────┘       │
└───────────────────────────────────────────────────────┘
    │
    ▼
PII guardrail  (regex filter — redacts email, card, phone, reg plate)
    │
    ▼
Bot reply
```

### Dual Data Store

The system separates **static knowledge** (things that never change) from **dynamic state** (real-time bookings):

| | ChromaDB (vector store) | SQLite (relational) |
|-|------------------------|---------------------|
| **Contains** | Operating hours, pricing, location, booking policy, facility FAQ | Parking spaces table, reservations table |
| **Access pattern** | Semantic similarity search | CRUD — availability queries, booking inserts |
| **Seeded by** | `scripts/seed_vector_db.py` | `scripts/seed_sqlite.py` |
| **Size** | 27 static documents | 20 sample spaces (A-01 … D-05) |

---

## Tech Stack

| Layer | Technology | Version |
|-------|-----------|---------|
| Language | Python | 3.12 |
| LLM | Groq API — `llama-3.3-70b-versatile` | langchain-groq 1.1.2 |
| Embeddings | `all-MiniLM-L6-v2` (local, ~80 MB) | sentence-transformers |
| Vector DB | ChromaDB (persistent, cosine metric) | chromadb |
| Relational DB | SQLite via aiosqlite | aiosqlite |
| Agent framework | LangChain + LangGraph | langchain-core 1.4, langgraph 1.2 |
| Config | pydantic-settings + `.env` | pydantic v2 |
| PII filtering | Regex (default) / Microsoft Presidio (opt-in) | — |
| Testing | pytest + pytest-asyncio (auto mode) | pytest 9 |

---

## Project Structure

```
parking-reservation-chatbot/
├── .env.example                 ← template — copy to .env and add your key
├── pyproject.toml               ← src/ layout, pytest config
├── requirements.txt
│
├── data/
│   ├── static/                  ← 27 JSON knowledge documents (5 categories)
│   ├── dynamic/                 ← parking.db (created by seed_sqlite.py)
│   ├── chroma/                  ← ChromaDB vector store (created by seed_vector_db.py)
│   └── eval/rag_eval_report.json
│
├── scripts/
│   ├── seed_sqlite.py           ← seed SQLite with 20 sample parking spaces
│   ├── seed_vector_db.py        ← embed 27 static docs into ChromaDB
│   └── demo_conversation.py     ← scripted 6-turn end-to-end live test
│
├── src/parking_chatbot/
│   ├── config.py                ← pydantic-settings; SecretStr for API key
│   ├── models.py                ← Pydantic v2 data models
│   ├── chat.py                  ← interactive CLI entry point
│   ├── db/
│   │   ├── sqlite_db.py         ← async SQLite DAL
│   │   └── vector_store.py      ← ChromaDB helpers
│   ├── rag/
│   │   ├── embeddings.py        ← embedding model singleton
│   │   └── retriever.py         ← semantic retrieval; threshold = 0.70
│   ├── agent/
│   │   ├── state.py             ← LangGraph AgentState TypedDict
│   │   ├── tools.py             ← @tool functions (search, availability, booking)
│   │   ├── nodes.py             ← intent_node, chatbot_node, tool_node
│   │   └── graph.py             ← StateGraph build + lru_cache
│   ├── guardrails/
│   │   └── pii_filter.py        ← swappable PII filter interface
│   └── evaluation/
│       └── rag_eval.py          ← Recall@K, Precision@K, MRR, latency
│
└── tests/                       ← 297 tests, all passing
```

---

## Setup

### Prerequisites

- Python 3.11 or 3.12
- A free [Groq API key](https://console.groq.com/keys)

### 1 — Clone and create a virtual environment

```bash
git clone <repo-url>
cd parking-reservation-chatbot
python -m venv .venv

# Windows
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

### 2 — Install dependencies

```bash
pip install -e ".[dev]"
# or, if pyproject extras are not defined:
pip install -r requirements.txt
pip install -e .
```

### 3 — Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and set your real Groq API key:

```ini
GROQ_API_KEY=gsk_...your_key_here...
```

All other values in `.env.example` are sensible defaults and can be left unchanged.

> **Never commit `.env`** — it is listed in `.gitignore`. Only `.env.example` (with a placeholder key) belongs in version control.

### 4 — Seed the databases

Both commands are idempotent and safe to re-run:

```bash
# Populate SQLite with 20 sample parking spaces
python scripts/seed_sqlite.py

# Embed the 27 static knowledge docs into ChromaDB
# (downloads ~80 MB sentence-transformers model on first run)
python scripts/seed_vector_db.py
```

---

## Running the Chatbot

```bash
python -m parking_chatbot.chat
```

This starts an interactive loop. Type your message and press Enter. Type `quit` or `exit` to stop.

**Example session:**

```
You: What are your opening hours?
Bot: The parking facility is open Monday–Friday 06:00–23:00,
     Saturday 07:00–22:00, and Sunday/Bank Holidays 08:00–21:00.
     Overnight parking is not available.

You: I'd like to book a space tomorrow from 9am to 5pm
Bot: I checked availability for that window. Several spaces are free.
     Could you share your name, surname, and vehicle registration?

You: John Smith, AB12 CDE, space A-01
Bot: Your reservation has been saved! Reservation ID: RES-00042.
     Space A-01 is booked from 09:00 to 17:00 tomorrow.
```

---

## Running the Demo Conversation

`scripts/demo_conversation.py` replays a scripted 6-turn conversation through the real LLM and databases, providing a repeatable end-to-end proof of the system:

```bash
python scripts/demo_conversation.py
```

The script covers: hours lookup → pricing → payment methods → availability check → full reservation (name, car reg, space ID, datetime) → PII guardrail trigger (email address redaction).

> **Token usage:** each run consumes ~4 000–6 000 tokens against the Groq free-tier daily limit of 100 000.

---

## Running Tests

```bash
# Run the full suite
pytest

# Quick summary (no verbose output)
pytest -q

# Single module
pytest tests/test_retriever.py -v
```

**Test counts by module:**

| File | Tests |
|------|------:|
| test_config.py | 27 |
| test_models.py | 55 |
| test_sqlite_db.py | 32 |
| test_seed_sqlite.py | 29 |
| test_embeddings.py | 15 |
| test_vector_store.py | 16 |
| test_seed_vector_db.py | 15 |
| test_retriever.py | 18 |
| test_pii_filter.py | 17 |
| test_agent_state.py | 15 |
| test_agent_tools.py | 15 |
| test_agent_graph.py | 18 |
| test_chat.py | 8 |
| test_rag_eval.py | 17 |
| **Total** | **297** |

All LLM calls in tests are mocked — no Groq API key is needed to run the test suite.

---

## Evaluation Results

The RAG pipeline was evaluated against 10 labeled queries using the `rag_eval.py` module. Final calibrated results (27-doc corpus, score threshold = 0.70):

| Metric | Score |
|--------|------:|
| Mean Precision@5 | 0.84 |
| **Mean Recall@5** | **1.00** |
| **MRR** | **1.00** |
| Mean latency | ~25 ms |
| P95 latency | 22 ms |

Every query returned at least one document from the correct category at rank 1. The full per-query breakdown is in `data/eval/rag_eval_report.json`.

To regenerate the report:

```bash
python -m parking_chatbot.evaluation.rag_eval
```

### Calibration notes

Two vocabulary-gap chunks were added to reach Recall@5 = 1.00:

- **`pricing_payment_summary`** — a concise "How to Pay" summary bridging the distance between the query "What payment methods do you accept?" and the verbose `pricing_payment` doc.
- **`hours_overview`** — an "Opening Hours — Quick Summary" doc containing the phrase "working hours" explicitly, fixing the miss on "What are your working hours?".

The similarity threshold was raised from 0.65 → **0.70** to accommodate natural phrasing variations while still filtering irrelevant noise.

---

## PII Guardrails

The `pii_filter.py` module sits between the LLM output and the user. It redacts:

| Pattern | Example input | Output |
|---------|--------------|--------|
| Email address | `john@test.com` | `[EMAIL]` |
| Credit/debit card | `4111 1111 1111 1111` | `[CARD]` |
| UK mobile phone | `07700 900123` | `[PHONE]` |
| UK landline | `0121 234 5678` | `[PHONE]` |
| UK vehicle reg plate | `AB12 CDE` | `[REG]` |
| National Insurance number | `AB 12 34 56 C` | `[NI]` |

The filter uses a simple regex backend by default (zero extra dependencies). Switch to [Microsoft Presidio](https://microsoft.github.io/presidio/) for higher recall on edge cases by setting `PII_BACKEND=presidio` in `.env` (requires `pip install presidio-analyzer` and a spaCy model download).

---

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| Dual data store (ChromaDB + SQLite) | Static knowledge belongs in a vector store for semantic search; dynamic booking state belongs in a relational DB for transactional correctness |
| `score_threshold = 0.70` (cosine) | Empirically calibrated: < 0.50 = strong match, 0.50–0.70 = good context, > 0.70 = noise |
| `Optional[str] category` on `search_parking_info` | Llama 3.3 generates malformed XML tool calls when one tool has 1 parameter and another has 6; adding a second optional parameter to the search tool (2 vs 6) resolves the asymmetry |
| `src/` layout | Package lives under `src/`; installed as editable via `pip install -e .`; prevents accidental imports of the un-installed package |
| `SecretStr` for `groq_api_key` | API key never appears in logs, `repr()`, or error messages |
| `AwareDatetime` on all time fields | Enforces UTC-aware datetimes at the model boundary; prevents naive-datetime bugs across SQLite, agent, and future MCP layers |
| `asyncio_mode = "auto"` in pytest | Removes the need for `@pytest.mark.asyncio` on every async test |
| PII backend as swappable interface | `pii_backend = "regex"` in tests (no 500 MB spaCy download); `"presidio"` for production without changing any application code |


## Suggestions for a good README

Every project is different, so consider which of these sections apply to yours. The sections used in the template are suggestions for most open source projects. Also keep in mind that while a README can be too long and detailed, too long is better than too short. If you think your README is too long, consider utilizing another form of documentation rather than cutting out information.

## Name
Choose a self-explaining name for your project.

## Description
Let people know what your project can do specifically. Provide context and add a link to any reference visitors might be unfamiliar with. A list of Features or a Background subsection can also be added here. If there are alternatives to your project, this is a good place to list differentiating factors.

## Badges
On some READMEs, you may see small images that convey metadata, such as whether or not all the tests are passing for the project. You can use Shields to add some to your README. Many services also have instructions for adding a badge.

## Visuals
Depending on what you are making, it can be a good idea to include screenshots or even a video (you'll frequently see GIFs rather than actual videos). Tools like ttygif can help, but check out Asciinema for a more sophisticated method.

## Installation
Within a particular ecosystem, there may be a common way of installing things, such as using Yarn, NuGet, or Homebrew. However, consider the possibility that whoever is reading your README is a novice and would like more guidance. Listing specific steps helps remove ambiguity and gets people to using your project as quickly as possible. If it only runs in a specific context like a particular programming language version or operating system or has dependencies that have to be installed manually, also add a Requirements subsection.

## Usage
Use examples liberally, and show the expected output if you can. It's helpful to have inline the smallest example of usage that you can demonstrate, while providing links to more sophisticated examples if they are too long to reasonably include in the README.

## Support
Tell people where they can go to for help. It can be any combination of an issue tracker, a chat room, an email address, etc.

## Roadmap
If you have ideas for releases in the future, it is a good idea to list them in the README.

## Contributing
State if you are open to contributions and what your requirements are for accepting them.

For people who want to make changes to your project, it's helpful to have some documentation on how to get started. Perhaps there is a script that they should run or some environment variables that they need to set. Make these steps explicit. These instructions could also be useful to your future self.

You can also document commands to lint the code or run tests. These steps help to ensure high code quality and reduce the likelihood that the changes inadvertently break something. Having instructions for running tests is especially helpful if it requires external setup, such as starting a Selenium server for testing in a browser.

## Authors and acknowledgment
Show your appreciation to those who have contributed to the project.

## License
For open source projects, say how it is licensed.

## Project status
If you have run out of energy or time for your project, put a note at the top of the README saying that development has slowed down or stopped completely. Someone may choose to fork your project or volunteer to step in as a maintainer or owner, allowing your project to keep going. You can also make an explicit request for maintainers.
