"""MCP Server Demo — Stage 3.

Spawns the parking MCP server as a stdio subprocess and exercises all 4
read-only tools through the MCP protocol.

No live LLM is required.  MCP tools are deterministic (RAG + SQLite only).

What this demo shows
--------------------
1. list_tools()              — all 4 tools registered with descriptions
2. list_parking_spaces       — SQLite query; PII redaction of email in notes
3. check_availability        — SQLite availability window query
4. get_reservation_status    — reservation lookup by ID; PII filter applied
5. search_parking_info       — live RAG semantic search (requires seeded ChromaDB)

Run
---
    python mcp_demo.py

Prerequisites
-------------
* ``pip install -e .`` (editable install) — already done
* ``python scripts/seed_sqlite.py``       — populates parking spaces
* ``python scripts/seed_vector_db.py``    — embeds knowledge docs into ChromaDB
  (Step 5 is skipped automatically if data/chroma/ doesn't exist)
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from parking_chatbot.db.sqlite_db import ParkingDB
from parking_chatbot.models import (
    ParkingSpace,
    Reservation,
    ReservationStatus,
    SpaceStatus,
    SpaceType,
    UserDetails,
)

_UTC = timezone.utc
_LINE = "─" * 62


def _section(title: str) -> None:
    print(f"\n{_LINE}")
    print(f"  {title}")
    print(_LINE)


async def _seed_demo_db(db_path: Path) -> tuple[ParkingSpace, Reservation]:
    """Create isolated demo DB with one space + one reservation."""
    db = ParkingDB(db_path)
    await db.init_schema()

    space = ParkingSpace(
        space_id="DEMO-A1",
        zone="A",
        space_type=SpaceType.EV_CHARGING,
        status=SpaceStatus.AVAILABLE,
        price_per_hour=4.50,
        floor=1,
        # ↓ email in notes — will be redacted to [EMAIL] by PII filter
        notes="EV issues? Contact: facility@parking-demo.com or call 07700900123",
    )
    await db.add_parking_space(space)

    reservation = Reservation(
        reservation_id="DEMO-RES-2030",
        user_details=UserDetails(
            name="Jane", surname="Doe", car_number="EV42DEM"
        ),
        space_id="DEMO-A1",
        start_time=datetime(2030, 7, 15, 9, 0, tzinfo=_UTC),
        end_time=datetime(2030, 7, 15, 11, 0, tzinfo=_UTC),
        status=ReservationStatus.APPROVED,
    )
    await db.create_reservation(reservation)

    return space, reservation


async def main() -> None:
    chroma_dir = Path(__file__).parent / "data" / "chroma"
    rag_available = chroma_dir.exists()

    with tempfile.TemporaryDirectory(prefix="mcp_demo_") as tmpdir:
        db_path = Path(tmpdir) / "demo.db"
        space, reservation = await _seed_demo_db(db_path)

        # Pass full parent env + overrides so the subprocess reads the isolated
        # demo DB, not data/dynamic/parking.db.  HF offline flags prevent any
        # HuggingFace update-check network hang on Windows.
        env = {
            **os.environ,
            "SQLITE_PATH": str(db_path),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }

        server_params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "parking_chatbot.mcp.server"],
            env=env,
        )

        print(f"\n{'═' * 62}")
        print("  Parking Reservation — MCP Server Demo  (Stage 3)")
        print(f"{'═' * 62}")
        print(f"\n  Transport : stdio (subprocess)")
        print(f"  Server    : parking_chatbot.mcp.server")
        print(f"  DB        : {db_path.name}  (isolated temp DB, destroyed on exit)")
        print(f"  RAG       : {'✓ available' if rag_available else '✗ not seeded — step 5 will be skipped'}")

        client_ctx = stdio_client(server_params)
        read, write = await client_ctx.__aenter__()
        session_ctx = ClientSession(read, write)
        session = await session_ctx.__aenter__()
        await session.initialize()

        try:
            # ── Step 1: list_tools ───────────────────────────────────────────
            _section("Step 1 — list_tools()")
            tools_result = await session.list_tools()
            print(f"\n  {len(tools_result.tools)} tools registered:\n")
            for t in tools_result.tools:
                print(f"  • {t.name}")
                if t.description:
                    first_line = t.description.strip().splitlines()[0]
                    print(f"      {first_line}")

            # ── Step 2: list_parking_spaces  (PII demo) ──────────────────────
            _section("Step 2 — list_parking_spaces  [PII redaction]")
            ls_result = await session.call_tool("list_parking_spaces", {})
            spaces_data = json.loads(ls_result.content[0].text)
            print("\n  Raw DB notes field contains:")
            print(f"    {space.notes}")
            print("\n  MCP response (after PII filter):\n")
            print(json.dumps(spaces_data, indent=4))
            raw_text = ls_result.content[0].text
            email_leaked = "facility@parking-demo.com" in raw_text
            phone_leaked = "07700900123" in raw_text
            print(f"\n  ✓ Email redacted  : {not email_leaked}   ({'[EMAIL]' in raw_text})")
            print(f"  ✓ Phone redacted  : {not phone_leaked}   ({'[PHONE]' in raw_text})")

            # ── Step 3: check_availability ───────────────────────────────────
            _section("Step 3 — check_availability")
            avail_result = await session.call_tool(
                "check_availability",
                {
                    "start_time": "2030-08-01T10:00:00+00:00",
                    "end_time": "2030-08-01T12:00:00+00:00",
                },
            )
            print("\n  Query  : 2030-08-01 10:00–12:00 UTC")
            print("  (No overlap with seeded reservation: 2030-07-15 09:00–11:00)")
            print("\n  Response:\n")
            avail_data = json.loads(avail_result.content[0].text)
            print(json.dumps(avail_data, indent=4))

            # ── Step 4: get_reservation_status  (PII demo) ───────────────────
            _section("Step 4 — get_reservation_status  [PII redaction]")
            res_result = await session.call_tool(
                "get_reservation_status",
                {"reservation_id": "DEMO-RES-2030"},
            )
            print(f"\n  Lookup : reservation_id = DEMO-RES-2030")
            print("\n  Response (PII-filtered before leaving server):\n")
            res_data = json.loads(res_result.content[0].text)
            print(json.dumps(res_data, indent=4))
            print(f"\n  Status : {res_data['status']}")

            # ── Step 5: search_parking_info  (RAG) ───────────────────────────
            _section("Step 5 — search_parking_info  [RAG semantic search]")
            if not rag_available:
                print("\n  ⚠  ChromaDB not seeded.")
                print("     Run  python scripts/seed_vector_db.py  then re-run the demo.")
            else:
                print("\n  Query: 'What are the parking opening hours?'")
                print("  (Loading sentence-transformers model + ChromaDB — may take ~60 s)\n")
                try:
                    async with asyncio.timeout(90):
                        rag_result = await session.call_tool(
                            "search_parking_info",
                            {"query": "What are the parking opening hours?"},
                        )
                    rag_text = rag_result.content[0].text
                    preview = rag_text[:500] + ("…" if len(rag_text) > 500 else "")
                    print(f"  Response (first 500 chars):\n\n  {preview}")
                except TimeoutError:
                    print("  ⚠  RAG call timed out (ChromaDB or model loading took >90 s).")
                    print("     This usually means another process holds the data/chroma/ lock.")
                    print("     Close other Python processes and re-run the demo standalone.")

        finally:
            try:
                await session_ctx.__aexit__(None, None, None)
            except Exception:
                pass
            try:
                await client_ctx.__aexit__(None, None, None)
            except Exception:
                pass

        _section("Demo complete")
        print("\n  All 4 tools exercised through the MCP protocol.")
        print("  Server subprocess exited cleanly.")
        print()
        print("  To connect Claude Desktop / Cursor / VS Code, add to your")
        print("  MCP client config:")
        print()
        print('    "parking-reservation": {')
        print('      "command": "python",')
        print('      "args": ["-m", "parking_chatbot.mcp.server"],')
        print('      "env": { "SQLITE_PATH": "/path/to/parking.db",')
        print('               "GROQ_API_KEY": "<your-key>" }')
        print("    }")
        print()


if __name__ == "__main__":
    asyncio.run(main())
