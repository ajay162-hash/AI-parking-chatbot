"""LangGraph agent state definition.

:class:`AgentState` is the single typed dict that flows through every node
in the LangGraph ``StateGraph``.  It intentionally keeps fields flat and
primitive-friendly so that LangGraph can serialise/restore state cleanly.

Collected reservation data is stored as individual optional fields rather
than nesting a :class:`~parking_chatbot.models.UserDetails` object so that
partial collection (mid-conversation) is straightforward.
"""

from __future__ import annotations

from typing import Annotated, Optional

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict, total=False):
    """Mutable state carried through the chatbot graph.

    All fields are *optional at construction* (``total=False``) — LangGraph
    merges partial state dicts returned by each node, so nodes only need to
    return the keys they want to update.

    Fields
    ------
    messages:
        Accumulated conversation history.  The special ``add_messages``
        reducer appends new messages rather than replacing the whole list,
        which is the standard LangGraph pattern.
    intent:
        Current detected intent.  One of:
        ``"greeting"`` | ``"info"`` | ``"availability"`` | ``"booking"`` |
        ``"cancellation"`` | ``"unknown"``.
        Drives conditional routing in :mod:`~parking_chatbot.agent.graph`.
    retrieved_context:
        Most recent RAG context string returned by the retriever.  Empty
        string when nothing has been retrieved yet.
    available_spaces:
        JSON-serialised list of available parking spaces (as returned by the
        ``check_availability`` tool).  Empty string before any query.
    user_name:
        Given name collected from the user during booking flow.
    user_surname:
        Surname collected from the user during booking flow.
    user_car_number:
        Vehicle registration plate collected from the user.
    reservation_space_id:
        Space ID the user has chosen / been allocated for their booking.
    reservation_start_time:
        ISO-8601 UTC string for the desired reservation start time.
    reservation_end_time:
        ISO-8601 UTC string for the desired reservation end time.
    reservation_id:
        ID of a completed reservation record (set after successful booking).
    error:
        Human-readable error message for the most recent failed operation.
        ``None`` when no error is present.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    intent: str
    retrieved_context: str
    available_spaces: str
    # --- reservation collection ---
    user_name: Optional[str]
    user_surname: Optional[str]
    user_car_number: Optional[str]
    reservation_space_id: Optional[str]
    reservation_start_time: Optional[str]
    reservation_end_time: Optional[str]
    reservation_id: Optional[str]
    error: Optional[str]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def initial_state() -> AgentState:
    """Return a blank :class:`AgentState` with safe default values.

    Use this at the start of every conversation to avoid ``KeyError`` on
    optional fields in node logic.
    """
    return AgentState(
        messages=[],
        intent="unknown",
        retrieved_context="",
        available_spaces="",
        user_name=None,
        user_surname=None,
        user_car_number=None,
        reservation_space_id=None,
        reservation_start_time=None,
        reservation_end_time=None,
        reservation_id=None,
        error=None,
    )


def has_user_details(state: AgentState) -> bool:
    """Return ``True`` if all three user-detail fields have been collected."""
    return bool(
        state.get("user_name")
        and state.get("user_surname")
        and state.get("user_car_number")
    )


def has_reservation_period(state: AgentState) -> bool:
    """Return ``True`` if both start and end times have been collected."""
    return bool(
        state.get("reservation_start_time") and state.get("reservation_end_time")
    )


def booking_complete(state: AgentState) -> bool:
    """Return ``True`` when enough info exists to attempt a booking."""
    return (
        has_user_details(state)
        and has_reservation_period(state)
        and bool(state.get("reservation_space_id"))
    )
