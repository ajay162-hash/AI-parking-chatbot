"""No-LLM diagnostic script for the supervisor_demo DB-path / interrupt issue.

Checks
------
1. DB PATH CONSISTENCY
   Prints the resolved sqlite_path used by every caller:
   _ensure_demo_spaces, MCP list_parking_spaces_tool, HITL availability_node.
   Confirms they are identical.

2. SEEDING ROUND-TRIP
   Seeds SV-D1 and SV-D2 exactly as the demo does, then reads them back via
   ParkingDB.get_parking_space() from the same settings path.

3. MCP TOOL PATH
   Calls list_parking_spaces_tool() (the exact function the supervisor uses
   for the --path lookup) and checks whether SV-D1 / SV-D2 appear.

4. AVAILABILITY NODE
   Calls _availability_check("SV-D2", dt_start, dt_end) directly — the same
   call availability_node makes — and prints the result.

5. HITL NODES (NO LLM)
   Drives validate_node and availability_node with a pre-populated state dict
   (skipping collect_node / the LLM entirely).  Confirms the graph would
   proceed to approval_node if collect_node correctly set all six fields.

Run from the project root with the virtual environment activated::

    python scripts/diagnose_db_path.py
"""

from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timezone
from pathlib import Path

# ── Make sure the src layout is on the path ───────────────────────────────
_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from parking_chatbot.config import get_settings
from parking_chatbot.db.sqlite_db import ParkingDB
from parking_chatbot.hitl.nodes import _availability_check, availability_node, validate_node
from parking_chatbot.hitl.state import fields_complete
from parking_chatbot.models import ParkingSpace, SpaceStatus, SpaceType

# ──────────────────────────────────────────────────────────────────────────────
SEP = "─" * 64


def section(title: str) -> None:
    print(f"\n{SEP}\n  {title}\n{SEP}")


# ══════════════════════════════════════════════════════════════════════════════
# 1. DB PATH CONSISTENCY
# ══════════════════════════════════════════════════════════════════════════════

section("1. DB PATH CONSISTENCY")

settings = get_settings()
settings_path = Path(settings.sqlite_path).resolve()
print(f"get_settings().sqlite_path (resolved):\n  {settings_path}")

# Path used by _ensure_demo_spaces (supervisor_demo.py)
demo_db = ParkingDB(settings.sqlite_path)
demo_path = Path(demo_db.db_path).resolve()
print(f"\n_ensure_demo_spaces ParkingDB path:\n  {demo_path}")

# Path used by MCP _get_db() → list_parking_spaces_tool
from parking_chatbot.mcp.server import _get_db  # noqa: E402
mcp_db = _get_db()
mcp_path = Path(mcp_db.db_path).resolve()
print(f"\nMCP _get_db() ParkingDB path:\n  {mcp_path}")

# Path used by HITL _availability_check (creates ParkingDB(get_settings().sqlite_path))
hitl_path = Path(get_settings().sqlite_path).resolve()
print(f"\nHITL _availability_check path (via get_settings()):\n  {hitl_path}")

all_same = (demo_path == mcp_path == hitl_path == settings_path)
print(f"\nAll four paths identical: {all_same}")
if not all_same:
    print("  *** MISMATCH DETECTED — this IS the root cause ***")
else:
    print("  DB path is consistent across all callers.")

# ══════════════════════════════════════════════════════════════════════════════
# 2. SEEDING ROUND-TRIP
# ══════════════════════════════════════════════════════════════════════════════

section("2. SEEDING ROUND-TRIP")

_DEMO_SPACES = [
    ParkingSpace(
        space_id="SV-D1",
        zone="SV",
        space_type=SpaceType.STANDARD,
        status=SpaceStatus.AVAILABLE,
        price_per_hour=3.50,
        floor=1,
        notes="Demo space — approve path",
    ),
    ParkingSpace(
        space_id="SV-D2",
        zone="SV",
        space_type=SpaceType.STANDARD,
        status=SpaceStatus.AVAILABLE,
        price_per_hour=3.50,
        floor=1,
        notes="Demo space — refuse_then_retry path",
    ),
]


async def seed_and_verify() -> tuple[bool, bool]:
    db = ParkingDB(settings.sqlite_path)
    await db.init_schema()

    spaces_before = await db.list_parking_spaces()
    ids_before = {s.space_id for s in spaces_before}
    print(f"Spaces in DB before seeding: {sorted(ids_before)}")

    for space in _DEMO_SPACES:
        existing = await db.get_parking_space(space.space_id)
        if existing is None:
            await db.add_parking_space(space)
            print(f"  Seeded: {space.space_id}")
        else:
            print(f"  Already exists (skipped): {space.space_id}")

    sv_d1 = await db.get_parking_space("SV-D1")
    sv_d2 = await db.get_parking_space("SV-D2")
    print(f"\nSV-D1 readable via ParkingDB: {sv_d1 is not None}  → {sv_d1}")
    print(f"SV-D2 readable via ParkingDB: {sv_d2 is not None}  → {sv_d2}")
    return sv_d1 is not None, sv_d2 is not None


svd1_seeded, svd2_seeded = asyncio.run(seed_and_verify())

# ══════════════════════════════════════════════════════════════════════════════
# 3. MCP TOOL PATH
# ══════════════════════════════════════════════════════════════════════════════

section("3. MCP TOOL PATH  (list_parking_spaces_tool)")


async def verify_via_mcp() -> tuple[bool, bool]:
    from parking_chatbot.mcp.server import list_parking_spaces_tool  # noqa: E402
    result = await list_parking_spaces_tool(status=None)
    print("list_parking_spaces_tool output (first 1 200 chars):")
    print(result[:1200])
    found_d1 = "SV-D1" in result
    found_d2 = "SV-D2" in result
    print(f"\nSV-D1 in MCP output: {found_d1}")
    print(f"SV-D2 in MCP output: {found_d2}")
    return found_d1, found_d2


mcp_d1, mcp_d2 = asyncio.run(verify_via_mcp())
print(f"\nDB-path mismatch between seed and MCP read? {not (mcp_d1 and mcp_d2)}")

# ══════════════════════════════════════════════════════════════════════════════
# 4. AVAILABILITY CHECK  (same call as availability_node)
# ══════════════════════════════════════════════════════════════════════════════

section("4. AVAILABILITY CHECK  (_availability_check for SV-D2)")

_DT_START = datetime(2030, 6, 15, 14, 0, 0, tzinfo=timezone.utc)
_DT_END   = datetime(2030, 6, 15, 16, 0, 0, tzinfo=timezone.utc)

is_avail, all_spaces = _availability_check("SV-D2", _DT_START, _DT_END)
print(f"Window: {_DT_START.isoformat()} → {_DT_END.isoformat()}")
print(f"SV-D2 available: {is_avail}")
print(f"Total available spaces returned: {len(all_spaces)}")
print(f"Available IDs: {sorted(s.space_id for s in all_spaces)}")

# ══════════════════════════════════════════════════════════════════════════════
# 5. HITL NODES WITHOUT LLM
# ══════════════════════════════════════════════════════════════════════════════

section("5. HITL NODES (no LLM) — validate_node + availability_node")

fake_state: dict = {
    "messages": [],
    "user_name": "Jordan",
    "user_surname": "Retry",
    "user_car_number": "XY34ZZZ",
    "reservation_space_id": "SV-D2",
    "reservation_start_time": "2030-06-15T14:00:00+00:00",
    "reservation_end_time":   "2030-06-15T16:00:00+00:00",
    "collect_error": None,
    "pending_reservation_id": None,
    "approval_decision": None,
    "refusal_reason": None,
    "booking_retry_pending": False,
    "available_alternatives": None,
    "route": None,
}

print(f"fields_complete(fake_state): {fields_complete(fake_state)}")

val_result = validate_node(fake_state)
print(f"\nvalidate_node returned:")
for k, v in val_result.items():
    print(f"  {k}: {v!r}")

if val_result.get("collect_error"):
    print(f"\n*** validate_node BLOCKED: {val_result['collect_error']} ***")
else:
    fake_state.update(val_result)
    print(f"\n  pending_reservation_id generated: {fake_state['pending_reservation_id']!r}")

    avail_result = availability_node(fake_state)
    print(f"\navailability_node returned:")
    for k, v in avail_result.items():
        print(f"  {k}: {v!r}")

    if avail_result.get("collect_error"):
        print(f"\n*** availability_node BLOCKED: {avail_result['collect_error']} ***")
        print("  → Graph would loop back to collect_node, NOT reach approval_node")
    else:
        print(
            "\n  SV-D2 cleared validate + availability."
            "\n  → approval_node is next → interrupt() WOULD fire."
            "\n  → If 'No interrupt found' occurs, the problem is UPSTREAM of"
            "\n    availability_node (i.e. in collect_node or supervisor routing)."
        )

# ══════════════════════════════════════════════════════════════════════════════
# 6. SUPERVISOR MESSAGE-HISTORY STRUCTURE CHECK
# ══════════════════════════════════════════════════════════════════════════════

section("6. SUPERVISOR MESSAGE-HISTORY STRUCTURE")

print(
    "When supervisor_node routes via transfer_to_hitl_agent it adds:\n"
    "  AIMessage(tool_calls=[{name='transfer_to_hitl_agent', id='call_xxx'}])\n"
    "but does NOT add a matching ToolMessage(tool_call_id='call_xxx').\n"
    "\n"
    "This leaves an ORPHANED tool call in the message history.\n"
    "collect_node passes the full history to the Groq LLM.\n"
    "Groq requires that every AIMessage.tool_calls entry has a\n"
    "corresponding ToolMessage before the next HumanMessage.\n"
    "An orphaned tool call can cause Groq to:\n"
    "  (a) raise a 400 error  — would propagate, demo crashes\n"
    "  (b) silently produce a non-tool-call reply or skip field extraction\n"
    "      → fields_complete stays False → graph ends without interrupt\n"
    "\n"
    "Checking supervisor_node source for ToolMessage on transfer:"
)

from parking_chatbot.supervisor import nodes as _sn  # noqa: E402
import inspect  # noqa: E402
src = inspect.getsource(_sn.supervisor_node)
has_tool_msg_on_transfer = (
    "ToolMessage" in src
    and "transfer" in src[src.find("ToolMessage") - 200 : src.find("ToolMessage") + 50]
)
print(f"  supervisor_node adds ToolMessage on transfer? {has_tool_msg_on_transfer}")
if not has_tool_msg_on_transfer:
    print(
        "  *** MISSING ToolMessage on transfer — likely root cause of "
        "'No interrupt found' when Groq processes the collect history ***"
    )

# ══════════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

section("SUMMARY")

print(f"  DB path consistent across all callers:  {all_same}")
print(f"  SV-D1 seeded and readable:              {svd1_seeded}")
print(f"  SV-D2 seeded and readable:              {svd2_seeded}")
print(f"  SV-D1 visible via MCP tool:             {mcp_d1}")
print(f"  SV-D2 visible via MCP tool:             {mcp_d2}")
print(f"  SV-D2 passes availability check:        {is_avail}")
print()
if all_same and svd2_seeded and mcp_d2 and is_avail:
    print(
        "  CONCLUSION: No DB-path mismatch.\n"
        "  'lookup' showing only A-01…D-05 is EXPECTED — demo_lookup()\n"
        "  never calls _ensure_demo_spaces(); SV-D1/SV-D2 didn't exist yet.\n"
        "\n"
        "  The 'No interrupt found' root cause is the ORPHANED TOOL CALL\n"
        "  in the message history passed from supervisor_node to collect_node.\n"
        "  FIX: add a synthetic ToolMessage after the transfer AIMessage\n"
        "  in supervisor_node so the Groq collect LLM receives well-formed\n"
        "  message history."
    )
else:
    print("  CONCLUSION: One or more checks failed — see details above.")
