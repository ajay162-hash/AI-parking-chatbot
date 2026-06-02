"""LangChain tools exposed to the chatbot agent.

Each function is decorated with :func:`langchain_core.tools.tool` so that
:class:`~langchain_core.language_models.chat_models.BaseChatModel` instances
with tool-calling support can invoke them automatically.

Tools
-----
search_parking_info
    Semantic search over the static parking knowledge base.
    PII filter is applied to the returned context before it reaches the LLM.
check_availability
    Query SQLite for spaces available in a given time window.
save_reservation_details
    Validate and commit a new reservation to SQLite.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Optional

from langchain_core.tools import tool

from parking_chatbot.config import get_settings
from parking_chatbot.db.sqlite_db import ParkingDB
from parking_chatbot.guardrails.pii_filter import get_pii_filter
from parking_chatbot.models import (
    Reservation,
    ReservationStatus,
    SpaceType,
    UserDetails,
)
from parking_chatbot.rag.retriever import get_retriever

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_utc(value: str) -> datetime:
    """Parse an ISO-8601 string and ensure it is UTC-aware.

    Raises
    ------
    ValueError
        If the string cannot be parsed or is not timezone-aware.
    """
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError(
            f"Datetime '{value}' must be timezone-aware (e.g. '2026-06-01T10:00:00+00:00')."
        )
    return dt.astimezone(timezone.utc)


def _run_async(coro):
    """Run an async coroutine from synchronous tool code.

    LangChain tools are called synchronously by the agent executor, so we
    need to bridge into async SQLite calls.  When no event loop is running
    we use ``asyncio.run``; when a loop is already running (e.g. inside
    pytest-asyncio) we offload to a thread pool to avoid deadlocks.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop is not None and loop.is_running():
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            future = ex.submit(asyncio.run, coro)
            return future.result()
    else:
        return asyncio.run(coro)


# ---------------------------------------------------------------------------
# Tool: search_parking_info
# ---------------------------------------------------------------------------


@tool
def search_parking_info(query: str) -> str:
    """Search the parking facility knowledge base for information.

    Use this tool to answer questions about opening hours, pricing, location,
    booking policy, amenities, or any general parking facility information.

    Parameters
    ----------
    query:
        A natural-language question or search phrase, e.g.
        "What are the opening hours on weekends?" or "How much does EV charging cost?".

    Returns
    -------
    str
        Relevant context passages retrieved from the knowledge base, with PII
        redacted.  Returns an empty string if nothing relevant is found.
    """
    try:
        retriever = get_retriever()
        context = retriever.retrieve_context(query)
        if not context:
            return "No relevant information found for that query."
        pf = get_pii_filter()
        return pf.filter(context)
    except Exception as exc:  # noqa: BLE001
        log.error("search_parking_info error: %s", exc)
        return f"Knowledge base search failed: {exc}"


# ---------------------------------------------------------------------------
# Tool: check_availability
# ---------------------------------------------------------------------------


@tool
def check_availability(
    start_time: str,
    end_time: str,
    space_type: Optional[str] = None,
) -> str:
    """Check which parking spaces are available for a given time period.

    Parameters
    ----------
    start_time:
        Desired reservation start in ISO-8601 UTC format, e.g.
        ``"2026-06-01T10:00:00+00:00"``.
    end_time:
        Desired reservation end in ISO-8601 UTC format.
    space_type:
        Optional filter.  One of ``"STANDARD"``, ``"COMPACT"``,
        ``"DISABLED"``, ``"EV_CHARGING"``.  Omit to show all types.

    Returns
    -------
    str
        JSON array of available spaces, or a plain-text error message.
    """
    try:
        dt_start = _parse_utc(start_time)
        dt_end = _parse_utc(end_time)
        if dt_end <= dt_start:
            return "Error: end_time must be after start_time."

        stype: Optional[SpaceType] = None
        if space_type:
            try:
                stype = SpaceType(space_type.upper())
            except ValueError:
                valid = [e.value for e in SpaceType]
                return f"Unknown space_type '{space_type}'. Valid values: {valid}"

        settings = get_settings()
        db = ParkingDB(settings.sqlite_path)

        async def _query():
            async with db:
                return await db.get_available_spaces(dt_start, dt_end, stype)

        spaces = _run_async(_query())
        if not spaces:
            return "No spaces available for the requested period."

        payload = [
            {
                "space_id": sp.space_id,
                "zone": sp.zone,
                "space_type": sp.space_type.value,
                "price_per_hour": sp.price_per_hour,
                "floor": sp.floor,
            }
            for sp in spaces
        ]
        return json.dumps(payload, indent=2)

    except Exception as exc:  # noqa: BLE001
        log.error("check_availability error: %s", exc)
        return f"Availability check failed: {exc}"


# ---------------------------------------------------------------------------
# Tool: save_reservation_details
# ---------------------------------------------------------------------------


@tool
def save_reservation_details(
    name: str,
    surname: str,
    car_number: str,
    space_id: str,
    start_time: str,
    end_time: str,
) -> str:
    """Validate and save a parking reservation to the database.

    Call this tool only once all required details have been confirmed by the
    user.  It validates the data, creates a ``PENDING`` reservation, and
    returns the reservation ID on success.

    Parameters
    ----------
    name:
        User's given name.
    surname:
        User's family name.
    car_number:
        Vehicle registration plate (e.g. ``"AB12 CDE"``).
    space_id:
        The parking space to reserve (must be available for the period).
    start_time:
        Reservation start in ISO-8601 UTC format.
    end_time:
        Reservation end in ISO-8601 UTC format.

    Returns
    -------
    str
        Success message containing the reservation ID, or an error message.
    """
    try:
        # Validate user details via Pydantic model
        user = UserDetails(name=name, surname=surname, car_number=car_number)
        dt_start = _parse_utc(start_time)
        dt_end = _parse_utc(end_time)
        if dt_end <= dt_start:
            return "Error: end_time must be after start_time."

        reservation = Reservation(
            user_details=user,
            space_id=space_id,
            start_time=dt_start,
            end_time=dt_end,
            status=ReservationStatus.PENDING,
        )

        settings = get_settings()
        db = ParkingDB(settings.sqlite_path)

        async def _save():
            async with db:
                await db.init_schema()
                await db.create_reservation(reservation)

        _run_async(_save())
        return (
            f"Reservation confirmed! Your booking ID is {reservation.reservation_id}. "
            f"Space {space_id} is reserved from {start_time} to {end_time}."
        )

    except Exception as exc:  # noqa: BLE001
        log.error("save_reservation_details error: %s", exc)
        return f"Reservation failed: {exc}"


# ---------------------------------------------------------------------------
# Registry (for easy access in nodes/graph)
# ---------------------------------------------------------------------------

PARKING_TOOLS = [search_parking_info, check_availability, save_reservation_details]
