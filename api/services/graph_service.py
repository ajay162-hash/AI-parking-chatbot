"""Business logic for invoking and resuming the LangGraph supervisor graph.

Interrupt detection
-------------------
After every ``ainvoke`` call (including after ``GraphInterrupt`` is raised)
the snapshot is inspected for pending interrupt payloads::

    snapshot = graph.get_state(config)
    for task in snapshot.tasks:
        for intr in task.interrupts:
            return intr.value   # approval payload

The interrupt payload from ``approval_node`` contains:
    reservation_id, name, surname, car_number,
    space_id, start_time, end_time, action_required

Resume
------
``Command(resume={"decision": "approve"|"refuse", "reason": ...})`` is
passed to ``ainvoke`` to continue past the interrupt.
"""

from __future__ import annotations

import logging

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphInterrupt
from langgraph.types import Command

from api.services.session_store import SessionData

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _extract_interrupt_payload(graph, config: dict) -> dict | None:
    """Return the first interrupt payload found in the graph snapshot, or None."""
    snapshot = graph.get_state(config)
    for task in snapshot.tasks:
        for intr in getattr(task, "interrupts", ()):
            return getattr(intr, "value", intr)
    return None


def _extract_last_ai_content(state_values: dict) -> str | None:
    """Return the text of the last non-tool-call AIMessage, or None."""
    messages = state_values.get("messages", [])
    last_ai = next(
        (
            m for m in reversed(messages)
            if isinstance(m, AIMessage)
            and m.content
            and not getattr(m, "tool_calls", None)
        ),
        None,
    )
    if last_ai is None:
        return None
    content = last_ai.content
    # Handle structured content blocks (list of dicts with "text" key)
    if isinstance(content, list):
        return " ".join(
            b.get("text", "") for b in content if isinstance(b, dict)
        ).strip() or None
    return str(content) or None


def _config(session: SessionData) -> dict:
    return {"configurable": {"thread_id": session.thread_id}}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def invoke_graph(session: SessionData, message: str) -> dict:
    """Send a user message to the supervisor graph and return a structured result.

    Returns one of:
    - ``{"type": "approval_required", "approval_payload": {...}}``
    - ``{"type": "message", "content": str, "route": str | None}``
    - ``{"type": "error", "content": str}``
    """
    config = _config(session)
    log.debug(
        "invoke_graph → thread=%s  msg=%r",
        session.thread_id,
        message[:60],
    )

    result: dict | None = None
    try:
        result = await session.graph.ainvoke(
            {"messages": [HumanMessage(content=message)]},
            config,
        )
    except GraphInterrupt:
        # LangGraph raises GraphInterrupt in some versions; swallow and check state
        log.debug("invoke_graph: GraphInterrupt raised — checking snapshot for approval payload")
        pass
    except Exception as exc:  # noqa: BLE001
        log.error("invoke_graph: ainvoke raised unexpected exception", exc_info=True)
        return {"type": "error", "content": f"Graph error: {exc}"}

    # Check for pending interrupt (approval required)
    payload = _extract_interrupt_payload(session.graph, config)
    if payload is not None:
        log.debug("invoke_graph: interrupt detected — approval_required (reservation_id=%s)",
                  payload.get("reservation_id") if isinstance(payload, dict) else "?")
        session.pending_approval = payload
        return {
            "type": "approval_required",
            "approval_payload": payload,
        }

    # Normal (non-interrupt) response
    state_values: dict = result if isinstance(result, dict) else {}
    if not state_values:
        state_values = session.graph.get_state(config).values or {}

    content = _extract_last_ai_content(state_values)

    # The supervisor's "closing pass" always resets route → None after a
    # sub-agent finishes, so state_values["route"] is None for both RAG and
    # direct supervisor responses.  Recover the actual dispatch path by
    # walking state history backwards to find the last non-None route.
    route: str | None = state_values.get("route")
    if route is None:
        try:
            for past in session.graph.get_state_history(config):
                r = past.values.get("route")
                if r is not None:
                    route = r
                    break
        except Exception:  # noqa: BLE001
            pass

    # If route is still None (supervisor answered via MCP tool directly),
    # detect ToolMessages in the recent turn to label it "mcp_agent".
    if route is None:
        msgs = state_values.get("messages", [])
        if any(isinstance(m, ToolMessage) for m in msgs[-6:]):
            route = "mcp_agent"

    log.debug("invoke_graph ← type=message  route=%s  content=%r", route,
              (content or "")[:80])
    return {
        "type": "message",
        "content": content or "(no response generated)",
        "route": route,
    }


async def resume_graph(
    session: SessionData,
    decision: str,
    reason: str = "",
) -> dict:
    """Resume a graph that is paused at an interrupt (approval node).

    Parameters
    ----------
    session:
        Session containing the graph + checkpointer.
    decision:
        ``"approve"`` or ``"refuse"``.
    reason:
        Optional human-readable reason (shown to user on refusal).

    Returns
    -------
    dict
        ``{"type": "message", "content": str, "booking_id": str | None}``
        or ``{"type": "approval_required", ...}`` if another interrupt fires.
    """
    config = _config(session)

    resume_payload: dict = {"decision": decision}
    if reason:
        resume_payload["reason"] = reason

    result: dict | None = None
    try:
        result = await session.graph.ainvoke(
            Command(resume=resume_payload),
            config,
        )
    except GraphInterrupt:
        pass
    except Exception as exc:  # noqa: BLE001
        return {"type": "error", "content": f"Graph error on resume: {exc}"}

    # Check whether a *second* interrupt was raised (edge case)
    payload = _extract_interrupt_payload(session.graph, config)
    if payload is not None:
        session.pending_approval = payload
        return {"type": "approval_required", "approval_payload": payload}

    session.pending_approval = None

    state_values: dict = result if isinstance(result, dict) else {}
    if not state_values:
        state_values = session.graph.get_state(config).values or {}

    content = _extract_last_ai_content(state_values)
    if not content:
        content = (
            "Booking approved and confirmed."
            if decision == "approve"
            else "Booking refused."
        )

    booking_id: str | None = state_values.get("pending_reservation_id")

    return {
        "type": "message",
        "content": content,
        "booking_id": booking_id,
    }
