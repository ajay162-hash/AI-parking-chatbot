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
