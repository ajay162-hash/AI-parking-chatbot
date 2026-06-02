"""LangChain tools available to the supervisor agent.

Two categories of tools are defined here:

Transfer tools
--------------
``transfer_to_rag_agent`` and ``transfer_to_hitl_agent`` are ``@tool``-decorated
so the supervisor LLM can call them by name.  Their *return values are never
used*; ``supervisor_node`` reads ``response.tool_calls[0]["name"]`` and sets
``state["route"]`` directly (Option B — conditional edge pattern).  The
function bodies exist only to make the tools callable in unit tests.

MCP-backed read-only tools
--------------------------
``search_parking_info`` and ``check_availability`` are the existing LangChain
tools from ``parking_chatbot.agent.tools`` — imported directly (no re-wrapping,
DRY).

``get_reservation_status`` and ``list_parking_spaces`` are thin async wrappers
around the MCP server functions.  They call the underlying Python functions
directly — bypassing the stdio subprocess transport — to avoid ChromaDB
file-lock contention and subprocess overhead when running in-process.

All six tools are collected in :data:`SUPERVISOR_TOOLS` for binding to the
supervisor LLM in ``supervisor_node``.
"""

from __future__ import annotations

from langchain_core.tools import tool

# Re-use the existing LangChain tools from the RAG agent — no duplication.
from parking_chatbot.agent.tools import check_availability, search_parking_info
from parking_chatbot.mcp.server import (
    get_reservation_status_tool,
    list_parking_spaces_tool,
)


# ---------------------------------------------------------------------------
# Transfer tools  (signal routing — return value is ignored by supervisor_node)
# ---------------------------------------------------------------------------


@tool
def transfer_to_rag_agent(reason: str) -> str:
    """Delegate the conversation to the RAG information agent.

    Use when the user asks about parking policies, opening hours, pricing,
    location, or any factual question that does not require booking.

    Parameters
    ----------
    reason:
        One-sentence explanation of why this transfer is appropriate.
        Logged for observability; not shown to the user.
    """
    return "transfer:rag_agent"


@tool
def transfer_to_hitl_agent(reason: str) -> str:
    """Delegate the conversation to the HITL booking agent.

    Use when the user wants to create, modify, or cancel a reservation, or
    when they have expressed clear intent to book a parking space.

    Parameters
    ----------
    reason:
        One-sentence explanation of why this transfer is appropriate.
        Logged for observability; not shown to the user.
    """
    return "transfer:hitl_agent"


# ---------------------------------------------------------------------------
# Async wrappers for MCP DB tools
# ---------------------------------------------------------------------------


@tool
async def get_reservation_status(reservation_id: str) -> str:
    """Look up a parking reservation by booking ID.

    Returns PII-filtered JSON with reservation details, or a not-found
    message if the ID does not exist.

    Parameters
    ----------
    reservation_id:
        The booking ID string (e.g. ``"RES-0001"`` or a UUID).
    """
    return await get_reservation_status_tool(reservation_id)


@tool
async def list_parking_spaces(status: str | None = None) -> str:
    """List all parking spaces, optionally filtered by operational status.

    Returns a PII-filtered JSON array of space objects.

    Parameters
    ----------
    status:
        Optional filter: ``"AVAILABLE"``, ``"OCCUPIED"``, ``"RESERVED"``,
        or ``"MAINTENANCE"``.  Omit to list all spaces.
    """
    return await list_parking_spaces_tool(status)


# ---------------------------------------------------------------------------
# Ordered tool list — bind all six to the supervisor LLM in supervisor_node
# ---------------------------------------------------------------------------

SUPERVISOR_TOOLS: list = [
    transfer_to_rag_agent,
    transfer_to_hitl_agent,
    search_parking_info,
    check_availability,
    get_reservation_status,
    list_parking_spaces,
]
