"""LangGraph node functions for the HITL reservation-approval agent.

Nodes implemented here (M4)
---------------------------
collect_node
    Conversational LLM node that gathers all six reservation fields
    (name, surname, car_number, space_id, start_time, end_time).
    Uses the ``update_reservation_fields`` tool so the LLM can record
    extracted values in a single call.  Each value is validated via
    Pydantic / ``_parse_utc`` before being written to state.  On invalid
    input, ``collect_error`` is set and returned to the LLM on the next
    turn so it can ask the user to correct their answer.

validate_node
    Assembles :class:`~parking_chatbot.models.UserDetails` from state and
    performs cross-field validation (``end_time > start_time``, space ID
    present).  Generates ``pending_reservation_id`` **only on success** and
    stores it in state.  This UUID is later *read* by ``approval_node`` — it
    is never (re-)generated there, preventing ID duplication on the
    interrupt/resume re-execution cycle.

Nodes added in M5
-----------------
availability_node, approval_node, approved_node, refused_node
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from pydantic import ValidationError

from parking_chatbot.config import get_settings
from parking_chatbot.hitl.state import HitlState, fields_complete, missing_fields
from parking_chatbot.models import UserDetails

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Datetime helper (local copy — avoids coupling to agent.tools private API)
# ---------------------------------------------------------------------------

def _parse_utc(value: str) -> datetime:
    """Parse an ISO-8601 string and ensure it is UTC-aware.

    Raises
    ------
    ValueError
        If the string cannot be parsed or has no timezone information.
    """
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError(
            f"Datetime '{value}' must be timezone-aware "
            "(e.g. '2026-06-01T10:00:00+00:00')."
        )
    return dt.astimezone(timezone.utc)


# ---------------------------------------------------------------------------
# Field-extraction tool  (schema only — processed manually in collect_node)
# ---------------------------------------------------------------------------

@tool
def update_reservation_fields(
    name: Optional[str] = None,
    surname: Optional[str] = None,
    car_number: Optional[str] = None,
    space_id: Optional[str] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
) -> str:
    """Record one or more reservation fields extracted from the user's message.

    Call this whenever the user supplies any of: their first name, surname,
    vehicle registration plate (car_number), parking space ID (space_id),
    reservation start time (start_time) or end time (end_time).
    Provide times in ISO-8601 UTC format, e.g. '2026-06-10T14:00:00+00:00'.
    """
    return "fields noted"


# ---------------------------------------------------------------------------
# Internal helpers for collect_node
# ---------------------------------------------------------------------------

def _collect_status_lines(state: HitlState) -> str:
    """Return a human-readable summary of collected vs missing fields."""
    field_map: list[tuple[str, str, Optional[str]]] = [
        ("user_name",              "First name",       state.get("user_name")),
        ("user_surname",           "Surname",          state.get("user_surname")),
        ("user_car_number",        "Car registration", state.get("user_car_number")),
        ("reservation_space_id",   "Space ID",         state.get("reservation_space_id")),
        ("reservation_start_time", "Start time",       state.get("reservation_start_time")),
        ("reservation_end_time",   "End time",         state.get("reservation_end_time")),
    ]
    lines = []
    for _key, label, value in field_map:
        marker = f"[DONE] {value}" if value else "[MISSING]"
        lines.append(f"  {label}: {marker}")
    return "\n".join(lines)


def _build_collect_prompt(state: HitlState) -> str:
    """Build the system prompt for collect_node."""
    status_block = _collect_status_lines(state)

    error_block = ""
    if state.get("collect_error"):
        error_block = (
            f"\n[WARNING] Previous validation error: {state['collect_error']}\n"
            "Please ask the user to provide a corrected value.\n"
        )

    alts_block = ""
    if state.get("available_alternatives"):
        alts_block = (
            f"\n[INFO] The previously requested space is unavailable. "
            f"Available alternatives: {state['available_alternatives']}\n"
            "Please ask the user to choose one of these space IDs.\n"
        )

    return f"""You are a parking reservation assistant collecting booking details.

Collected so far:
{status_block}{error_block}{alts_block}
Instructions:
- Ask politely for the NEXT missing field only (do not bundle multiple questions).
- When the user provides a value, call update_reservation_fields immediately to record it.
- Convert any date/time the user mentions into ISO-8601 UTC before calling the tool
  (example: "tomorrow 2 pm BST" -> "2026-06-03T13:00:00+00:00").
- Accept vehicle plates in common formats (e.g. "AB12 CDE", "ABC123") and pass as-is.
- Do NOT ask for fields already marked [DONE].
- Acknowledge each value the user provides before moving to the next field."""


def _process_field_update(
    tc: dict[str, Any],
) -> tuple[dict[str, Any], Optional[str], ToolMessage]:
    """Validate tool-call args and return ``(state_updates, error_msg, ToolMessage)``.

    Each supplied field is validated independently:

    * ``name`` / ``surname`` — stripped; rejected if blank.
    * ``car_number`` — routed through :class:`~parking_chatbot.models.UserDetails`
      so the plate-regex and uppercase normalisation from Stage 1 are applied.
    * ``space_id`` — stripped; rejected if blank.
    * ``start_time`` / ``end_time`` — parsed by :func:`_parse_utc`; must be
      timezone-aware.

    Parameters
    ----------
    tc:
        A single tool-call dict from ``AIMessage.tool_calls``.

    Returns
    -------
    tuple[dict, str | None, ToolMessage]
        State updates to merge, an optional error string, and a ToolMessage
        to append to the message history.
    """
    args: dict[str, Any] = tc.get("args", {})
    updates: dict[str, Any] = {}
    errors: list[str] = []

    if args.get("name"):
        v = str(args["name"]).strip()
        if v:
            updates["user_name"] = v
        else:
            errors.append("First name cannot be blank.")

    if args.get("surname"):
        v = str(args["surname"]).strip()
        if v:
            updates["user_surname"] = v
        else:
            errors.append("Surname cannot be blank.")

    if args.get("car_number"):
        try:
            ud = UserDetails(
                name="placeholder",
                surname="placeholder",
                car_number=str(args["car_number"]),
            )
            updates["user_car_number"] = ud.car_number  # normalised uppercase
        except ValidationError as exc:
            msg = exc.errors()[0]["msg"].replace("Value error, ", "")
            errors.append(f"Invalid car registration: {msg}")

    if args.get("space_id"):
        v = str(args["space_id"]).strip()
        if v:
            updates["reservation_space_id"] = v
        else:
            errors.append("Space ID cannot be blank.")

    if args.get("start_time"):
        try:
            dt = _parse_utc(str(args["start_time"]))
            updates["reservation_start_time"] = dt.isoformat()
        except (ValueError, TypeError) as exc:
            errors.append(f"Invalid start time: {exc}")

    if args.get("end_time"):
        try:
            dt = _parse_utc(str(args["end_time"]))
            updates["reservation_end_time"] = dt.isoformat()
        except (ValueError, TypeError) as exc:
            errors.append(f"Invalid end time: {exc}")

    error_msg: Optional[str] = "; ".join(errors) if errors else None
    tm_content = json.dumps(updates) if updates else "No valid fields extracted."
    tm = ToolMessage(content=tm_content, tool_call_id=tc["id"])
    return updates, error_msg, tm


def _get_collect_llm() -> Any:
    """Return a ChatGroq instance bound with the update_reservation_fields tool."""
    settings = get_settings()
    llm = ChatGroq(
        api_key=settings.groq_api_key.get_secret_value(),
        model=settings.groq_model,
        temperature=0.0,
    )
    return llm.bind_tools([update_reservation_fields])


# ---------------------------------------------------------------------------
# collect_node
# ---------------------------------------------------------------------------

def collect_node(state: HitlState) -> dict[str, Any]:
    """Gather reservation fields through conversational LLM interaction.

    Each call corresponds to one user turn.  The LLM is instructed to call
    ``update_reservation_fields`` with any values it can extract from the
    latest user message.  Field values are individually validated via Pydantic
    (car registration) and :func:`_parse_utc` (datetimes) before being written
    to state.

    Validation errors are stored in ``collect_error`` so the LLM can explain
    the problem to the user on the next turn.  A successful field extraction
    always clears ``collect_error``.

    Parameters
    ----------
    state:
        Current :class:`~parking_chatbot.hitl.state.HitlState`.

    Returns
    -------
    dict
        Partial state update: at minimum ``{"messages": [ai_response]}``.
        May also include updated field values and ``collect_error``.
    """
    system_message = SystemMessage(content=_build_collect_prompt(state))
    history = list(state.get("messages", []))
    llm = _get_collect_llm()

    response: AIMessage = llm.invoke([system_message] + history)

    # Start with the LLM response; clear any previous collect_error by default
    updates: dict[str, Any] = {
        "messages": [response],
        "collect_error": None,
    }

    # Process the first update_reservation_fields tool call, if any
    if hasattr(response, "tool_calls") and response.tool_calls:
        for tc in response.tool_calls:
            if tc["name"] == "update_reservation_fields":
                field_updates, error_msg, tm = _process_field_update(tc)
                updates.update(field_updates)
                if error_msg:
                    updates["collect_error"] = error_msg
                # Append ToolMessage so message history stays well-formed
                updates["messages"].append(tm)
                break  # one tool call per turn is sufficient

    return updates


# ---------------------------------------------------------------------------
# validate_node
# ---------------------------------------------------------------------------

def validate_node(state: HitlState) -> dict[str, Any]:
    """Cross-validate all collected fields and generate ``pending_reservation_id``.

    Performs three checks beyond what ``collect_node`` validates field-by-field:

    1. :class:`~parking_chatbot.models.UserDetails` construction — catches any
       edge-case plate issues that slipped through.
    2. ``end_time > start_time`` — cross-field constraint.
    3. ``space_id`` is non-empty.

    On **success**:  generates a fresh UUID stored as ``pending_reservation_id``
    and clears ``collect_error``.

    On **failure**:  sets ``collect_error`` with a descriptive message and clears
    ``pending_reservation_id`` so the routing function sends the graph back to
    ``collect_node``.

    .. important::
        ``pending_reservation_id`` is generated **here**, not in
        ``approval_node``.  LangGraph re-executes ``approval_node`` from the
        top when a graph resumes after ``interrupt()``.  Generating the UUID
        here (an earlier, non-interrupted node) guarantees it is stable across
        that re-execution.

    Parameters
    ----------
    state:
        Current :class:`~parking_chatbot.hitl.state.HitlState`.

    Returns
    -------
    dict
        ``{"pending_reservation_id": <uuid>, "collect_error": None}`` on
        success, or ``{"pending_reservation_id": None, "collect_error": <msg>}``
        on failure.
    """
    try:
        # 1. UserDetails validates name, surname, and car_number plate format
        UserDetails(
            name=state.get("user_name") or "",
            surname=state.get("user_surname") or "",
            car_number=state.get("user_car_number") or "",
        )

        # 2. Parse and cross-validate datetimes
        start_str = state.get("reservation_start_time") or ""
        end_str = state.get("reservation_end_time") or ""

        if not start_str:
            raise ValueError("Start time is required.")
        if not end_str:
            raise ValueError("End time is required.")

        dt_start = _parse_utc(start_str)
        dt_end = _parse_utc(end_str)

        if dt_end <= dt_start:
            raise ValueError("End time must be strictly after start time.")

        # 3. Space ID
        if not (state.get("reservation_space_id") or "").strip():
            raise ValueError("Parking space ID is required.")

        # All checks passed — generate the reservation UUID
        return {
            "pending_reservation_id": str(uuid.uuid4()),
            "collect_error": None,
        }

    except (ValidationError, ValueError) as exc:
        return {
            "collect_error": str(exc),
            "pending_reservation_id": None,
        }
