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

Nodes implemented here (M5)
----------------------------
availability_node
    Queries SQLite for the requested space + time window using the same
    overlap logic as Stage 1 (PENDING/APPROVED block; REFUSED/COMPLETED
    do not).  If the space is available the graph proceeds to
    ``approval_node``.  If the space is taken, up to five alternatives of
    the same space type are surfaced in ``available_alternatives`` and
    ``collect_error`` is set so ``collect_node`` can present them to the
    user.  ``reservation_space_id`` is cleared, forcing the user to pick
    a new space.  Only requests confirmed available reach the approver.

approval_node
    Calls ``interrupt()`` to pause the graph and surface the pending
    reservation to a human approver.

    **Design invariants (Refinement #3)**:

    * ``pending_reservation_id`` is *read* from state — never generated
      here.  UUID generation lives in ``validate_node`` so it is stable
      across the interrupt/resume re-execution of this node.
    * The pre-``interrupt()`` block is **side-effect free** (no DB writes,
      no mutations, no UUID generation).  It runs twice: once on first
      execution (graph suspends) and once on resume.
    * The approver payload is **not PII-filtered** (Refinement #2) — the
      approver is a trusted internal role who needs the real ``car_number``
      to verify the request.

    On resume, ``interrupt()`` returns the value passed to
    ``Command(resume=...)``.  The node extracts ``decision`` and optional
    ``reason``, updates state, and returns.

approved_node
    Writes the reservation to SQLite **after** human approval.

    * Uses ``state["pending_reservation_id"]`` as the reservation UUID —
      the same ID the approver saw, so audit trail is consistent.
    * Performs a **double-booking guard** re-check immediately before the
      DB write.  A slow human approval could allow another booking to fill
      the slot in the interim; if the slot is no longer free the node
      returns an error state and the graph loops back to collection.
    * Applies the PII filter to the end-user-facing confirmation message
      (Refinement #2).

refused_node
    Applies the PII filter to the decline message and resets approval
    state fields so the user can optionally retry.  Keeps all collected
    personal details intact to avoid re-asking for name/surname/plate.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.types import interrupt
from pydantic import ValidationError

from parking_chatbot.config import get_settings
from parking_chatbot.db.sqlite_db import ParkingDB
from parking_chatbot.guardrails.pii_filter import get_pii_filter
from parking_chatbot.hitl.state import HitlState, fields_complete, missing_fields
from parking_chatbot.models import Reservation, ReservationStatus, SpaceStatus, UserDetails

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
# Field-recording tools  (one per field — avoids Groq 400 null-arg errors)
# ---------------------------------------------------------------------------
# Each tool takes exactly the parameter(s) it records.  Using a single
# multi-Optional tool caused Groq to reject calls where unused fields were
# explicitly set to null (BadRequestError 400 "tool call validation failed").

@tool
def set_name(name: str) -> str:
    """Record the user's first name."""
    return "name noted"


@tool
def set_surname(surname: str) -> str:
    """Record the user's surname (last name)."""
    return "surname noted"


@tool
def set_car_number(car_number: str) -> str:
    """Record the vehicle registration plate number (e.g. 'AB12 CDE')."""
    return "car number noted"


@tool
def set_space_id(space_id: str) -> str:
    """Record the chosen parking space ID (e.g. 'A-01').
    Only call this with a space ID the user has explicitly stated.
    Never invent or guess a space ID.
    """
    return "space id noted"


@tool
def set_start_time(start_time: str) -> str:
    """Record the reservation start time.
    Convert to ISO-8601 UTC before calling (e.g. '2026-06-10T14:00:00+00:00').
    """
    return "start time noted"


@tool
def set_end_time(end_time: str) -> str:
    """Record the reservation end time.
    Convert to ISO-8601 UTC before calling (e.g. '2026-06-10T16:00:00+00:00').
    """
    return "end time noted"


@tool
def set_time_range(start_time: str, end_time: str) -> str:
    """Record BOTH start and end time when the user provides a range in one message
    (e.g. 'from 2 pm to 4 pm', 'tomorrow 10 am until noon').
    Convert both times to ISO-8601 UTC.
    """
    return "time range noted"


@tool
def cancel_booking() -> str:
    """Cancel the current booking and reset all collected information.
    Call this when the user says 'cancel', 'start over', 'forget it', etc.
    """
    return "booking cancelled"


# Names of all collect-phase tools — used for dispatch in collect_node.
_COLLECT_TOOL_NAMES = frozenset({
    "set_name", "set_surname", "set_car_number",
    "set_space_id", "set_start_time", "set_end_time",
    "set_time_range", "cancel_booking",
})

_COLLECT_TOOLS = [
    set_name, set_surname, set_car_number,
    set_space_id, set_start_time, set_end_time,
    set_time_range, cancel_booking,
]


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

    # When space_id is the next field to collect, proactively fetch and show
    # the available spaces so the LLM can present them and the user knows
    # which IDs to choose from.  Never let the LLM invent a space_id.
    spaces_block = ""
    need_space = (
        not state.get("reservation_space_id")
        and state.get("user_name")
        and state.get("user_surname")
        and state.get("user_car_number")
        and not state.get("available_alternatives")  # already shown via alts_block
    )
    if need_space:
        try:
            settings = get_settings()
            db = ParkingDB(settings.sqlite_path)
            spaces = _run_async(_list_all_available_async(db))
            if spaces:
                rows = [
                    f"  {sp.space_id}  "
                    f"Zone {sp.zone}  "
                    f"{getattr(sp.space_type, 'value', sp.space_type)}  "
                    f"₹{sp.price_per_hour:.2f}/hr"
                    + (f"  Floor {sp.floor}" if sp.floor is not None else "")
                    for sp in spaces
                ]
                spaces_block = (
                    "\n[AVAILABLE PARKING SPACES — choose one of these IDs]\n"
                    + "\n".join(rows)
                    + "\n"
                )
            else:
                spaces_block = "\n[INFO] No parking spaces are currently available.\n"
        except Exception as _e:  # noqa: BLE001
            log.warning("Could not fetch available spaces for prompt: %s", _e)

    space_id_rule = (
        "\n- CRITICAL: NEVER invent, guess, or assume a space_id. "
        "Only accept a space ID the user explicitly states in their message."
        if not state.get("reservation_space_id")
        else ""
    )

    return f"""You are a parking reservation assistant collecting booking details.

Collected so far:
{status_block}{error_block}{alts_block}{spaces_block}
Tools available to record fields (call the matching one as soon as the user provides a value):
  set_name(name)                        – user's first name
  set_surname(surname)                  – user's surname
  set_car_number(car_number)            – vehicle registration plate
  set_space_id(space_id)               – parking space ID from the list above
  set_start_time(start_time)           – start time in ISO-8601 UTC
  set_end_time(end_time)               – end time in ISO-8601 UTC
  set_time_range(start_time, end_time) – use this when user gives BOTH times at once
  cancel_booking()                      – if user says cancel / start over

Instructions:
- Ask politely for the NEXT missing field only (do not bundle multiple questions).
- Call the matching tool as soon as the user provides a value.
- The user is in India (IST, UTC+5:30). Always interpret natural-language times as IST.
  Convert to UTC before calling set_start_time / set_end_time / set_time_range.
  Example: "tomorrow 2 pm" from an Indian user = 2026-06-08T14:00:00+05:30 = 2026-06-08T08:30:00+00:00 UTC.
  If the user gives start AND end in one message, call set_time_range with both.
- Accept vehicle plates in common formats (e.g. "AB12 CDE", "ABC123") and pass as-is.
- Do NOT ask for fields already marked [DONE].
- Acknowledge each value the user provides before moving to the next field.
- When asking for the parking space ID, present the available spaces listed above.
- If you cannot parse a date/time, ask the user to rephrase — do NOT guess.{space_id_rule}"""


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
        v = str(args["space_id"]).strip().upper()
        if not v:
            errors.append("Space ID cannot be blank.")
        else:
            # Validate against available spaces in the DB.
            # If the DB is unreachable we fail-open (accept the ID as-is) so a
            # transient DB error doesn't block the booking flow.
            try:
                _settings = get_settings()
                _db = ParkingDB(_settings.sqlite_path)
                _spaces = _run_async(_list_all_available_async(_db))
                _valid_ids = {sp.space_id for sp in _spaces}
                if _valid_ids and v not in _valid_ids:
                    _fmt = ", ".join(sorted(_valid_ids))
                    errors.append(
                        f"'{v}' is not a valid available parking space. "
                        f"Please choose one of: {_fmt}"
                    )
                else:
                    updates["reservation_space_id"] = v
            except Exception:  # noqa: BLE001
                log.warning("Space ID DB lookup failed; accepting '%s' as-is.", v)
                updates["reservation_space_id"] = v

    if args.get("start_time"):
        try:
            dt = _parse_utc(str(args["start_time"]))
            updates["reservation_start_time"] = dt.isoformat()
        except (ValueError, TypeError):
            errors.append(
                "I couldn't understand that start time. "
                "Please try something like 'tomorrow 2 pm' or '2030-09-15T14:00:00+00:00'."
            )

    if args.get("end_time"):
        try:
            dt = _parse_utc(str(args["end_time"]))
            updates["reservation_end_time"] = dt.isoformat()
        except (ValueError, TypeError):
            errors.append(
                "I couldn't understand that end time. "
                "Please try something like 'tomorrow 4 pm' or '2030-09-15T16:00:00+00:00'."
            )

    error_msg: Optional[str] = "; ".join(errors) if errors else None
    tm_content = json.dumps(updates) if updates else "No valid fields extracted."
    tm = ToolMessage(content=tm_content, tool_call_id=tc["id"])
    return updates, error_msg, tm


def _get_collect_llm() -> Any:
    """Return a ChatGroq instance bound with all collect-phase field tools."""
    settings = get_settings()
    llm = ChatGroq(
        api_key=settings.groq_api_key.get_secret_value(),
        model=settings.groq_model,
        temperature=0.0,
    )
    return llm.bind_tools(_COLLECT_TOOLS)


def _invoke_llm_sync(llm: Any, messages: list, *, max_retries: int = 3) -> Any:
    """Call ``llm.invoke(messages)`` with exponential back-off on rate-limit errors.

    ``collect_node`` runs inside a LangGraph thread executor (not the async
    event loop), so ``time.sleep()`` is safe here.
    """
    import re as _re
    from groq import RateLimitError as _GroqRateLimitError  # noqa: PLC0415

    for _attempt in range(max_retries):
        try:
            return llm.invoke(messages)
        except _GroqRateLimitError as exc:
            if _attempt < max_retries - 1:
                _wait = 2 ** _attempt  # 1 s, 2 s
                log.warning(
                    "Collect LLM rate-limit hit; retrying in %ds (attempt %d/%d): %s",
                    _wait, _attempt + 1, max_retries, exc,
                )
                time.sleep(_wait)
            else:
                log.error("Collect LLM call failed after %d retries: %s",
                          max_retries, exc, exc_info=True)
                _m = _re.search(r"try again in ([\d]+m[\d.]+s)", str(exc))
                _hint = f" — retry in {_m.group(1)}" if _m else ""
                raise RuntimeError(
                    f"The service is temporarily at capacity (API quota limit reached){_hint}. "
                    "Please wait a moment and try again."
                ) from exc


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

    # ── Diagnostic: log every message being sent to the collect LLM ───────
    log.debug(
        "collect_node: sending %d messages to collect LLM (system + %d history)",
        1 + len(history),
        len(history),
    )
    for _idx, _m in enumerate(history):
        _mtype = type(_m).__name__
        _raw = _m.content or ""
        if isinstance(_raw, list):
            _raw = " ".join(b.get("text", "") for b in _raw if isinstance(b, dict))
        _short = str(_raw)[:120].replace("\n", "\\n")
        _tcs = getattr(_m, "tool_calls", None) or []
        _tc_str = ""
        if _tcs:
            _tc_str = " tc=" + str(
                [{"name": t["name"], "id": t.get("id"), "args": t.get("args", {})}
                 for t in _tcs]
            )
        _tcid = getattr(_m, "tool_call_id", None)
        _tcid_str = f" tool_call_id={_tcid!r}" if _tcid else ""
        log.debug(
            "  collect_node history[%d] %s: %r%s%s",
            _idx, _mtype, _short, _tc_str, _tcid_str,
        )
    # ── end diagnostic ─────────────────────────────────────────────────────

    try:
        response: AIMessage = _invoke_llm_sync(llm, [system_message] + history)
    except RuntimeError as _rate_err:
        # Rate limit fully exhausted — surface a readable message to the user
        from langchain_core.messages import AIMessage as _AI  # noqa: PLC0415
        return {"messages": [_AI(content=str(_rate_err))], "collect_error": None}

    # ── Diagnostic: log the collect LLM response ──────────────────────────
    _resp_content = response.content or ""
    if isinstance(_resp_content, list):
        _resp_content = " ".join(
            b.get("text", "") for b in _resp_content if isinstance(b, dict)
        )
    _resp_tcs = getattr(response, "tool_calls", None) or []
    log.debug(
        "collect_node RESPONSE: content=%r  has_tool_calls=%s",
        str(_resp_content)[:200],
        bool(_resp_tcs),
    )
    if _resp_tcs:
        for _ti, _tc in enumerate(_resp_tcs):
            log.debug(
                "  collect_node tc[%d]: name=%r  id=%r  arg_keys=%s",
                _ti, _tc.get("name"), _tc.get("id"),
                list(_tc.get("args", {}).keys()),
            )
            log.debug(
                "  collect_node tc[%d] args: %s",
                _ti, _tc.get("args", {}),
            )
    else:
        log.debug("  collect_node: no tool_calls in response")
    # ── end diagnostic ─────────────────────────────────────────────────────

    # Start with the LLM response; clear any previous collect_error by default
    updates: dict[str, Any] = {
        "messages": [response],
        "collect_error": None,
    }

    # Process all recognised collect-phase tool calls.
    if hasattr(response, "tool_calls") and response.tool_calls:
        for tc in response.tool_calls:
            if tc["name"] == "cancel_booking":
                # Reset all booking fields and confirm cancellation.
                updates.update({
                    "user_name": None,
                    "user_surname": None,
                    "user_car_number": None,
                    "reservation_space_id": None,
                    "reservation_start_time": None,
                    "reservation_end_time": None,
                    "collect_error": None,
                    "available_alternatives": None,
                })
                updates["messages"].append(
                    ToolMessage(content="Booking cancelled.", tool_call_id=tc["id"])
                )
                break
            if tc["name"] in _COLLECT_TOOL_NAMES:
                field_updates, error_msg, tm = _process_field_update(tc)
                updates.update(field_updates)
                if error_msg:
                    updates["collect_error"] = error_msg
                # Append ToolMessage so message history stays well-formed
                updates["messages"].append(tm)

        # When the LLM returned only a tool call (content is empty), it saved
        # the field but did not generate a user-facing follow-up question.
        # _extract_last_ai_content skips tool-call AIMessages, so the API would
        # return the *previous* question unchanged (stale repeat).
        # Fix: make a second LLM call with the ToolMessage in context so the
        # model sees the saved value and generates the next question in the
        # same turn.
        if not response.content:
            # Merge field updates into a temporary state copy so the prompt
            # correctly shows newly-saved fields as [DONE].
            updated_state: dict[str, Any] = {
                **state,
                **{k: v for k, v in updates.items() if k != "messages"},
            }
            follow_up_system = SystemMessage(content=_build_collect_prompt(updated_state))
            # History for the follow-up call: original history + the
            # tool-call AIMessage + ToolMessage just appended to updates.
            follow_up_history = history + updates["messages"]
            try:
                follow_up: AIMessage = _invoke_llm_sync(llm, [follow_up_system] + follow_up_history)
            except RuntimeError as _rate_err:
                updates["messages"].append(AIMessage(content=str(_rate_err)))
                return updates
            log.debug(
                "collect_node FOLLOW-UP: content=%r  has_tool_calls=%s",
                str(follow_up.content)[:200],
                bool(getattr(follow_up, "tool_calls", None)),
            )
            updates["messages"].append(follow_up)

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


# ===========================================================================
# M5 helpers — async DB bridge + availability utilities
# ===========================================================================

def _run_async(coro: Any) -> Any:
    """Run an async coroutine from synchronous node code.

    When no event loop is running (normal script execution) we use
    ``asyncio.run``.  When a loop is already running — e.g. inside
    ``pytest-asyncio`` with ``asyncio_mode = "auto"`` — we offload to a
    fresh thread to avoid a "this event loop is already running" error.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop is not None and loop.is_running():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            return ex.submit(asyncio.run, coro).result()
    return asyncio.run(coro)


async def _query_available_spaces_async(
    db: ParkingDB,
    dt_start: datetime,
    dt_end: datetime,
) -> list:
    """Return available spaces for the requested window (async helper)."""
    await db.init_schema()
    return await db.get_available_spaces(dt_start, dt_end)


async def _list_all_available_async(db: ParkingDB) -> list:
    """Return all spaces with AVAILABLE status (no time-window filter)."""
    await db.init_schema()
    return await db.list_parking_spaces(status=SpaceStatus.AVAILABLE)


async def _query_parking_space_async(db: ParkingDB, space_id: str) -> Any:
    """Return a single ParkingSpace by ID, or ``None`` (async helper)."""
    await db.init_schema()
    return await db.get_parking_space(space_id)


async def _write_reservation_async(db: ParkingDB, reservation: Reservation) -> None:
    """Persist a Reservation record (async helper)."""
    await db.init_schema()
    await db.create_reservation(reservation)


def _availability_check(
    space_id: str,
    dt_start: datetime,
    dt_end: datetime,
) -> tuple[bool, list]:
    """Return ``(is_available, all_available_spaces)`` for the window.

    Uses :meth:`~parking_chatbot.db.sqlite_db.ParkingDB.get_available_spaces`
    which applies the Stage 1 overlap rule: a space is blocked if it has a
    PENDING or APPROVED reservation that overlaps the window.

    Parameters
    ----------
    space_id:
        The specific space the user requested.
    dt_start, dt_end:
        UTC-aware window datetimes.

    Returns
    -------
    tuple[bool, list[ParkingSpace]]
        ``(True, spaces)`` if ``space_id`` is among the available spaces,
        ``(False, spaces)`` otherwise.  ``spaces`` is the full list of
        available spaces (may be used for building alternatives).
    """
    settings = get_settings()
    db = ParkingDB(settings.sqlite_path)
    spaces = _run_async(_query_available_spaces_async(db, dt_start, dt_end))
    available_ids = {sp.space_id for sp in spaces}
    return space_id in available_ids, spaces


def _build_alternatives_payload(
    spaces: list,
    preferred_type: Any,
    limit: int = 5,
) -> str:
    """Serialise up to *limit* alternative spaces as a JSON string.

    Spaces of *preferred_type* come first; remaining types fill up to limit.
    """
    same = [sp for sp in spaces if sp.space_type == preferred_type]
    other = [sp for sp in spaces if sp.space_type != preferred_type]
    candidates = (same + other)[:limit]
    return json.dumps(
        [
            {
                "space_id": sp.space_id,
                "zone": sp.zone,
                "type": sp.space_type.value,
                "price_per_hour": sp.price_per_hour,
            }
            for sp in candidates
        ]
    )


# ===========================================================================
# M5 nodes
# ===========================================================================

# ---------------------------------------------------------------------------
# availability_node
# ---------------------------------------------------------------------------

def availability_node(state: HitlState) -> dict[str, Any]:
    """Gate the approval path: only available reservations reach the approver.

    **Design choice for the unavailable path**: find up to five alternative
    spaces of the *same space type* as the requested space (falling back to
    any type if none match), serialise them into ``available_alternatives``,
    set ``collect_error`` with a user-facing explanation, and clear
    ``reservation_space_id`` so ``collect_node`` must ask the user to choose
    a new space.

    This matches Stage 1's behaviour (the live-test Turn 5 showed the LLM
    suggesting an alternative when A-01 was taken).

    The availability query uses the same overlap rule as Stage 1:
    PENDING/APPROVED reservations block a slot; REFUSED/COMPLETED do not.

    Parameters
    ----------
    state:
        Current :class:`~parking_chatbot.hitl.state.HitlState`.

    Returns
    -------
    dict
        Empty dict (proceed to approval) or error/alternatives state update
        (loop back to collection).
    """
    try:
        space_id = state.get("reservation_space_id") or ""
        dt_start = _parse_utc(state.get("reservation_start_time") or "")
        dt_end = _parse_utc(state.get("reservation_end_time") or "")

        is_available, all_spaces = _availability_check(space_id, dt_start, dt_end)

        if is_available:
            # Requested space is free — proceed to approval_node
            return {"collect_error": None, "available_alternatives": None}

        # ── Space is taken — find alternatives ───────────────────────────
        # Identify the type of the requested space so we can prefer same-type
        # alternatives.  Fall back gracefully if the space ID is unknown.
        settings = get_settings()
        db = ParkingDB(settings.sqlite_path)
        requested_space = _run_async(_query_parking_space_async(db, space_id))
        preferred_type = requested_space.space_type if requested_space else None

        if all_spaces:
            alts_json = _build_alternatives_payload(all_spaces, preferred_type)
            error_msg = (
                f"Space {space_id!r} is not available for the requested time. "
                "Please choose one of the available alternatives listed above."
            )
        else:
            alts_json = None
            error_msg = (
                f"Space {space_id!r} is not available and no other spaces are "
                "free for that time window. Please try a different time."
            )

        return {
            "collect_error": error_msg,
            "available_alternatives": alts_json,
            "reservation_space_id": None,   # force user to choose a new space
            "pending_reservation_id": None, # cleared; validate_node will regenerate
        }

    except Exception as exc:  # noqa: BLE001
        log.error("availability_node error: %s", exc)
        return {"collect_error": f"Availability check failed: {exc}"}


# ---------------------------------------------------------------------------
# approval_node
# ---------------------------------------------------------------------------

def approval_node(state: HitlState) -> dict[str, Any]:
    """Pause the graph and surface the pending reservation to a human approver.

    Pre-interrupt block
    ~~~~~~~~~~~~~~~~~~~
    Builds the approver payload from ``state`` — **read-only, zero side
    effects**.  This block executes *twice*: once on the initial run
    (graph suspends at ``interrupt()``) and once on resume (``interrupt()``
    returns immediately with the resume value).

    The payload is **not PII-filtered**: the approver is a trusted internal
    role who needs the real ``car_number`` to verify the booking.

    Post-interrupt block
    ~~~~~~~~~~~~~~~~~~~~
    ``interrupt()`` returns the value supplied to ``Command(resume=...)``.
    The node extracts ``decision`` (``"approve"`` or ``"refuse"``) and an
    optional ``reason``, writes them to state, and returns.

    Invariants (Refinement #3)
    ~~~~~~~~~~~~~~~~~~~~~~~~~~
    * ``pending_reservation_id`` is *read* from state, never generated.
    * No DB writes, no UUID generation, no mutations before ``interrupt()``.
    * The return dict never includes ``pending_reservation_id``, so it
      cannot be changed by this node.

    Parameters
    ----------
    state:
        Current :class:`~parking_chatbot.hitl.state.HitlState`.

    Returns
    -------
    dict
        ``{"approval_decision": "approve"|"refuse", "refusal_reason": ...}``
    """
    # ── Build approver payload (READ-ONLY — no side effects) ─────────────
    payload: dict[str, Any] = {
        "reservation_id":  state.get("pending_reservation_id"),  # READ, never write
        "name":            state.get("user_name"),
        "surname":         state.get("user_surname"),
        "car_number":      state.get("user_car_number"),          # REAL value, unredacted
        "space_id":        state.get("reservation_space_id"),
        "start_time":      state.get("reservation_start_time"),
        "end_time":        state.get("reservation_end_time"),
        "action_required": "APPROVE or REFUSE this parking reservation.",
    }

    # ── INTERRUPT ────────────────────────────────────────────────────────
    # First execution:  graph suspends; payload returned to the caller.
    # On resume:        interrupt() returns Command(resume=...) value immediately.
    # Everything above runs on BOTH executions — must stay side-effect free.
    # ─────────────────────────────────────────────────────────────────────
    resume_value: dict = interrupt(payload)

    # ── Post-resume: extract decision ────────────────────────────────────
    decision = str(resume_value.get("decision", "refuse")).lower().strip()
    reason_raw = resume_value.get("reason")
    reason: Optional[str] = str(reason_raw).strip() if reason_raw else None

    # NOTE: pending_reservation_id is intentionally NOT in this return dict.
    return {
        "approval_decision": decision,
        "refusal_reason": reason,
    }


# ---------------------------------------------------------------------------
# approved_node
# ---------------------------------------------------------------------------

def approved_node(state: HitlState) -> dict[str, Any]:
    """Write the approved reservation to SQLite and confirm to the user.

    Double-booking guard
    ~~~~~~~~~~~~~~~~~~~~
    Re-confirms availability immediately before the DB write.  A slow human
    review could allow another booking to fill the same slot in the interim.
    If the slot is no longer free, the node returns an error state (no DB
    write) so the graph can loop back to collection.

    PII handling
    ~~~~~~~~~~~~
    The end-user-facing confirmation message is passed through the PII
    filter (Refinement #2).  The ``car_number`` in the message will appear
    as ``[REG_PLATE]``.

    Reservation ID
    ~~~~~~~~~~~~~~
    Uses ``state["pending_reservation_id"]`` — the UUID generated by
    ``validate_node`` and shown to the approver — so the DB record matches
    what the approver saw.

    Parameters
    ----------
    state:
        Current :class:`~parking_chatbot.hitl.state.HitlState`.

    Returns
    -------
    dict
        On success: ``{"messages": [AIMessage(confirmation)]}``
        On double-booking: error state that routes back to collection.
    """
    space_id = state.get("reservation_space_id") or ""
    start_str = state.get("reservation_start_time") or ""
    end_str = state.get("reservation_end_time") or ""
    reservation_id = state.get("pending_reservation_id") or ""

    try:
        dt_start = _parse_utc(start_str)
        dt_end = _parse_utc(end_str)

        # ── Double-booking guard ──────────────────────────────────────────
        is_still_available, all_spaces = _availability_check(
            space_id, dt_start, dt_end
        )

        if not is_still_available:
            # Slot was taken while the human was reviewing — handle gracefully
            pf = get_pii_filter()
            alts_json = (
                _build_alternatives_payload(all_spaces, preferred_type=None)
                if all_spaces
                else None
            )
            user_msg = pf.filter(
                f"Space {space_id!r} became unavailable while awaiting approval. "
                "Please choose a different space."
            )
            return {
                "messages": [AIMessage(content=user_msg)],
                "collect_error": user_msg,
                "available_alternatives": alts_json,
                "approval_decision": None,      # reset for retry
                "reservation_space_id": None,   # user must re-select
                "pending_reservation_id": None, # validate_node will regenerate
            }

        # ── Write to SQLite (ONCE, here, after approval + guard) ─────────
        user = UserDetails(
            name=state.get("user_name") or "",
            surname=state.get("user_surname") or "",
            car_number=state.get("user_car_number") or "",
        )
        reservation = Reservation(
            reservation_id=reservation_id,   # pre-generated UUID from validate_node
            user_details=user,
            space_id=space_id,
            start_time=dt_start,
            end_time=dt_end,
            status=ReservationStatus.APPROVED,
        )

        settings = get_settings()
        db = ParkingDB(settings.sqlite_path)
        _run_async(_write_reservation_async(db, reservation))

        # ── PII-filtered confirmation for the end user ────────────────────
        pf = get_pii_filter()
        confirm_msg = pf.filter(
            f"Your reservation has been approved! "
            f"Booking ID: {reservation_id}. "
            f"Space: {space_id} | "
            f"{start_str} \u2192 {end_str}. "
            f"Name: {state.get('user_name')} {state.get('user_surname')}. "
            f"Vehicle: {state.get('user_car_number')}."
        )
        return {"messages": [AIMessage(content=confirm_msg)]}

    except Exception as exc:  # noqa: BLE001
        log.error("approved_node error: %s", exc)
        pf = get_pii_filter()
        err_msg = pf.filter(f"Reservation could not be saved: {exc}")
        return {
            "messages": [AIMessage(content=err_msg)],
            "collect_error": err_msg,
        }


# ---------------------------------------------------------------------------
# refused_node
# ---------------------------------------------------------------------------

def refused_node(state: HitlState) -> dict[str, Any]:
    """Inform the user of the declined request and reset for a potential retry.

    Applies the PII filter to the user-facing decline message (Refinement #2).

    Keeps ``user_name``, ``user_surname``, ``user_car_number``,
    ``reservation_start_time``, and ``reservation_end_time`` intact so that
    if the user wants to retry with the same personal details they do not
    need to re-enter them.  Only ``approval_decision``, ``refusal_reason``,
    and ``pending_reservation_id`` are cleared.

    Parameters
    ----------
    state:
        Current :class:`~parking_chatbot.hitl.state.HitlState`.

    Returns
    -------
    dict
        State update with a PII-filtered ``AIMessage`` and reset approval
        fields.
    """
    pf = get_pii_filter()

    reason = (state.get("refusal_reason") or "").strip()
    if reason:
        base_msg = (
            f"Your parking reservation request has been declined. "
            f"Reason: {reason}. "
            "Would you like to try a different time or space?"
        )
    else:
        base_msg = (
            "Your parking reservation request has been declined. "
            "Would you like to try a different time or space?"
        )

    user_msg = pf.filter(base_msg)

    return {
        "messages": [AIMessage(content=user_msg)],
        # Reset approval phase fields; personal/booking details kept for retry
        "approval_decision": None,
        "refusal_reason": None,
        "pending_reservation_id": None,  # validate_node regenerates on retry
        # Signal to the supervisor that the next user message is a retry.
        # Shared field name means this value is visible in SupervisorState after
        # the HITL sub-graph merges its output into the parent state.
        "booking_retry_pending": True,
    }
