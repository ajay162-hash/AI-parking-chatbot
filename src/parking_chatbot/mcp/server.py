"""MCP Server for the Parking Reservation Chatbot.

READ-ONLY BY DESIGN
===================
This server intentionally exposes ONLY read/query tools.  No write or mutation
tools (e.g. ``save_reservation_details``, ``update_space_status``) are exposed
here.  All reservation write paths are guarded by the Stage 2 HITL approval
workflow (``src/parking_chatbot/hitl/``).

**Future maintainers — do not add a save_reservation (or any mutation) tool to
this server** without first understanding the approval workflow in
``hitl/graph.py``.  Bypassing it would allow external MCP clients to create
reservations without human-in-the-loop approval, violating the core safety
invariant of this system.

PII POLICY
==========
Tools that return DB rows containing personal data (names, car numbers) pass
all output through :func:`~parking_chatbot.guardrails.pii_filter.get_pii_filter`
before it reaches the MCP protocol surface.  Internal trusted code (e.g. the
HITL nodes) may work with unredacted data; the MCP layer never should.

Tools Exposed
-------------
search_parking_info
    Semantic search over the static parking knowledge base (RAG + PII-filtered).
check_availability
    Query available parking spaces for a time window (SQLite).
get_reservation_status
    Look up a reservation by booking ID (SQLite, PII-filtered).
list_parking_spaces
    Browse all parking spaces, optionally filtered by status (SQLite,
    PII-filtered).

Transport
---------
Defaults to **stdio** — the standard for local MCP clients (Claude Desktop,
Cursor, VS Code MCP extensions).  To switch to streamable-HTTP for a remote
multi-client deployment::

    mcp.run(transport="streamable-http", host="0.0.0.0", port=8000)

Run
---
::

    python -m parking_chatbot.mcp.server          # stdio (default)
    mcp run src/parking_chatbot/mcp/server.py     # same via CLI
"""

from __future__ import annotations

import json
import logging
from typing import Optional

from mcp.server.fastmcp import FastMCP

from parking_chatbot.agent.tools import check_availability, search_parking_info
from parking_chatbot.config import get_settings
from parking_chatbot.db.sqlite_db import ParkingDB
from parking_chatbot.guardrails.pii_filter import get_pii_filter
from parking_chatbot.models import SpaceStatus

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# FastMCP application
# ---------------------------------------------------------------------------

mcp = FastMCP(
    name="parking-reservation",
    instructions=(
        "Read-only MCP tools for the Parking Reservation system. "
        "Use search_parking_info for policy/pricing questions, "
        "check_availability to find free spaces, "
        "get_reservation_status to look up a booking by ID, "
        "and list_parking_spaces to browse all spaces. "
        "No write or mutation tools are available here; reservation creation "
        "requires the human-in-the-loop approval workflow."
    ),
)


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------


def _get_db() -> ParkingDB:
    """Return a :class:`ParkingDB` pointing at the configured SQLite path.

    Calls :func:`~parking_chatbot.config.get_settings` so that test fixtures
    can override ``SQLITE_PATH`` and get a fresh isolated database without
    touching production data.
    """
    return ParkingDB(get_settings().sqlite_path)


# ---------------------------------------------------------------------------
# Tool 1: search_parking_info  (delegates to existing LangChain tool)
# ---------------------------------------------------------------------------


@mcp.tool(name="search_parking_info")
def search_parking_info_tool(query: str, category: Optional[str] = None) -> str:
    """Search the parking facility knowledge base.

    Use for questions about opening hours, pricing, location, booking policy,
    or general facility information.  ``category`` is an optional filter:
    ``hours``, ``pricing``, ``location``, ``booking``, ``general``.
    """
    return search_parking_info.invoke({"query": query, "category": category})


# ---------------------------------------------------------------------------
# Tool 2: check_availability  (delegates to existing LangChain tool)
# ---------------------------------------------------------------------------


@mcp.tool(name="check_availability")
def check_availability_tool(
    start_time: str,
    end_time: str,
    space_type: Optional[str] = None,
) -> str:
    """Check available parking spaces for a time window.

    ``start_time`` and ``end_time`` must be ISO-8601 UTC strings
    (e.g. ``2026-06-01T10:00:00+00:00``).  ``space_type`` is optional:
    ``STANDARD``, ``COMPACT``, ``DISABLED``, or ``EV_CHARGING``.
    """
    return check_availability.invoke(
        {"start_time": start_time, "end_time": end_time, "space_type": space_type}
    )


# ---------------------------------------------------------------------------
# Tool 3: get_reservation_status  (direct DB call, PII-filtered)
# ---------------------------------------------------------------------------


@mcp.tool(name="get_reservation_status")
async def get_reservation_status_tool(reservation_id: str) -> str:
    """Look up a reservation by booking ID.

    Returns reservation details as JSON with PII fields redacted, or a
    ``"not found"`` message if the ID does not exist.
    """
    try:
        db = _get_db()
        await db.init_schema()
        reservation = await db.get_reservation(reservation_id.strip())
        if reservation is None:
            return f"No reservation found with ID '{reservation_id.strip()}'."
        payload = {
            "reservation_id": reservation.reservation_id,
            "space_id": reservation.space_id,
            "user_name": reservation.user_details.name,
            "user_surname": reservation.user_details.surname,
            "car_number": reservation.user_details.car_number,
            "start_time": reservation.start_time.isoformat(),
            "end_time": reservation.end_time.isoformat(),
            "status": reservation.status.value,
            "created_at": reservation.created_at.isoformat(),
        }
        raw = json.dumps(payload)
        return get_pii_filter().filter(raw)
    except Exception as exc:  # noqa: BLE001
        log.error("get_reservation_status error: %s", exc)
        return f"Reservation lookup failed: {exc}"


# ---------------------------------------------------------------------------
# Tool 4: list_parking_spaces  (direct DB call, PII-filtered)
# ---------------------------------------------------------------------------


@mcp.tool(name="list_parking_spaces")
async def list_parking_spaces_tool(status: Optional[str] = None) -> str:
    """List all parking spaces, optionally filtered by operational status.

    ``status`` is optional: ``AVAILABLE``, ``OCCUPIED``, ``RESERVED``, or
    ``MAINTENANCE``.  Returns a JSON array with PII fields redacted.
    """
    try:
        space_status: Optional[SpaceStatus] = None
        if status:
            try:
                space_status = SpaceStatus(status.upper())
            except ValueError:
                valid = [e.value for e in SpaceStatus]
                return f"Unknown status '{status}'. Valid values: {valid}"

        db = _get_db()
        await db.init_schema()
        spaces = await db.list_parking_spaces(status=space_status)
        if not spaces:
            return "No spaces found."
        payload = [
            {
                "space_id": sp.space_id,
                "zone": sp.zone,
                "space_type": sp.space_type.value,
                "status": sp.status.value,
                "price_per_hour": sp.price_per_hour,
                "floor": sp.floor,
                "notes": sp.notes,
            }
            for sp in spaces
        ]
        raw = json.dumps(payload)
        return get_pii_filter().filter(raw)
    except Exception as exc:  # noqa: BLE001
        log.error("list_parking_spaces error: %s", exc)
        return f"Space listing failed: {exc}"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run()  # transport="stdio" by default
