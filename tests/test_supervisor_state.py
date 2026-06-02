"""Unit tests for SupervisorState and HITL state modifications (M9).

Tests verify:
- SupervisorState carries all required fields (routing + retry + HITL superset)
- add_messages reducer works correctly on SupervisorState.messages
- HitlState has the new booking_retry_pending field
- initial_hitl_state() includes booking_retry_pending=None
- refused_node sets booking_retry_pending=True in its return dict
- supervisor_node short-circuit fires correctly and clears the flag
- Shared field names between SupervisorState and HitlState are consistent
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from parking_chatbot.hitl.state import HitlState, initial_hitl_state
from parking_chatbot.supervisor.nodes import supervisor_node
from parking_chatbot.supervisor.state import SupervisorState

# ---------------------------------------------------------------------------
# SupervisorState field presence
# ---------------------------------------------------------------------------


def test_supervisor_state_has_messages_field():
    """messages field is present and accepts a list of BaseMessage."""
    s = SupervisorState(messages=[HumanMessage(content="hello")])
    assert len(s["messages"]) == 1


def test_supervisor_state_has_route_field():
    """route field accepts None and string values."""
    s: SupervisorState = {}
    assert s.get("route") is None
    s["route"] = "rag_agent"
    assert s["route"] == "rag_agent"


def test_supervisor_state_has_booking_retry_pending_field():
    """booking_retry_pending field is declared on SupervisorState."""
    s: SupervisorState = {"booking_retry_pending": True}
    assert s["booking_retry_pending"] is True


def test_supervisor_state_has_all_hitl_collection_fields():
    """All six HITL collection fields are present in SupervisorState."""
    hitl_collection_fields = {
        "user_name",
        "user_surname",
        "user_car_number",
        "reservation_space_id",
        "reservation_start_time",
        "reservation_end_time",
    }
    # TypedDict __annotations__ lists declared keys even with total=False
    declared = set(SupervisorState.__annotations__.keys())
    assert hitl_collection_fields.issubset(declared)


def test_supervisor_state_has_all_hitl_approval_fields():
    """Approval-phase and error fields are declared on SupervisorState."""
    approval_fields = {
        "pending_reservation_id",
        "available_alternatives",
        "approval_decision",
        "refusal_reason",
        "collect_error",
    }
    declared = set(SupervisorState.__annotations__.keys())
    assert approval_fields.issubset(declared)


# ---------------------------------------------------------------------------
# add_messages reducer on SupervisorState
# ---------------------------------------------------------------------------


def test_messages_add_messages_reducer():
    """Two states' messages lists are merged by the add_messages reducer."""
    from langgraph.graph.message import add_messages

    msgs_a = [HumanMessage(content="hi")]
    msgs_b = [AIMessage(content="hello")]
    merged = add_messages(msgs_a, msgs_b)
    assert len(merged) == 2
    assert merged[0].content == "hi"
    assert merged[1].content == "hello"


# ---------------------------------------------------------------------------
# HitlState: new booking_retry_pending field
# ---------------------------------------------------------------------------


def test_hitl_state_has_booking_retry_pending_field():
    """booking_retry_pending is declared in HitlState.__annotations__."""
    assert "booking_retry_pending" in HitlState.__annotations__


def test_initial_hitl_state_booking_retry_pending_is_none():
    """initial_hitl_state() initialises booking_retry_pending to None."""
    state = initial_hitl_state()
    assert state.get("booking_retry_pending") is None


# ---------------------------------------------------------------------------
# refused_node sets booking_retry_pending
# ---------------------------------------------------------------------------


def test_refused_node_sets_booking_retry_pending(tmp_path):
    """refused_node return dict includes booking_retry_pending=True."""
    from parking_chatbot.hitl.nodes import refused_node

    state: HitlState = {
        "messages": [],
        "approval_decision": "refuse",
        "refusal_reason": "Test refusal",
        "pending_reservation_id": "RES-001",
        "user_name": "Alice",
    }
    result = refused_node(state)
    assert result.get("booking_retry_pending") is True


def test_refused_node_clears_approval_fields(tmp_path):
    """refused_node resets approval_decision, refusal_reason, pending_reservation_id."""
    from parking_chatbot.hitl.nodes import refused_node

    state: HitlState = {
        "messages": [],
        "approval_decision": "refuse",
        "refusal_reason": "No reason",
        "pending_reservation_id": "RES-002",
    }
    result = refused_node(state)
    assert result["approval_decision"] is None
    assert result["refusal_reason"] is None
    assert result["pending_reservation_id"] is None


def test_refused_node_preserves_personal_details_in_messages():
    """refused_node adds an AIMessage (the user-facing decline text)."""
    from parking_chatbot.hitl.nodes import refused_node

    state: HitlState = {
        "messages": [],
        "approval_decision": "refuse",
    }
    result = refused_node(state)
    assert "messages" in result
    assert len(result["messages"]) == 1
    assert isinstance(result["messages"][0], AIMessage)


# ---------------------------------------------------------------------------
# Shared field name consistency between SupervisorState and HitlState
# ---------------------------------------------------------------------------

_SHARED_FIELDS = {
    "messages",
    "user_name",
    "user_surname",
    "user_car_number",
    "reservation_space_id",
    "reservation_start_time",
    "reservation_end_time",
    "pending_reservation_id",
    "available_alternatives",
    "approval_decision",
    "refusal_reason",
    "collect_error",
    "booking_retry_pending",
}


def test_shared_fields_exist_in_both_state_classes():
    """Every shared field is declared in both SupervisorState and HitlState."""
    supervisor_fields = set(SupervisorState.__annotations__.keys())
    hitl_fields = set(HitlState.__annotations__.keys())
    missing_in_supervisor = _SHARED_FIELDS - supervisor_fields
    missing_in_hitl = _SHARED_FIELDS - hitl_fields
    assert missing_in_supervisor == set(), f"Missing from SupervisorState: {missing_in_supervisor}"
    assert missing_in_hitl == set(), f"Missing from HitlState: {missing_in_hitl}"


# ---------------------------------------------------------------------------
# supervisor_node short-circuit
# ---------------------------------------------------------------------------


async def test_short_circuit_fires_when_booking_retry_pending():
    """supervisor_node returns route='hitl_agent' when booking_retry_pending=True."""
    state: SupervisorState = {"booking_retry_pending": True, "messages": []}
    result = await supervisor_node(state)
    assert result["route"] == "hitl_agent"


async def test_short_circuit_clears_booking_retry_pending():
    """supervisor_node sets booking_retry_pending=False after consuming the flag."""
    state: SupervisorState = {"booking_retry_pending": True, "messages": []}
    result = await supervisor_node(state)
    assert result["booking_retry_pending"] is False


async def test_short_circuit_does_not_fire_when_flag_is_false():
    """When booking_retry_pending=False, short-circuit is skipped and LLM path is reached."""
    state: SupervisorState = {"booking_retry_pending": False, "messages": []}
    # Patch _get_llm to raise a sentinel so we can confirm the LLM path was entered
    with patch(
        "parking_chatbot.supervisor.nodes._get_llm",
        side_effect=RuntimeError("LLM path reached"),
    ):
        with pytest.raises(RuntimeError, match="LLM path reached"):
            await supervisor_node(state)


async def test_short_circuit_does_not_fire_when_flag_is_none():
    """When booking_retry_pending is absent, short-circuit is skipped and LLM path is reached."""
    state: SupervisorState = {"messages": []}
    with patch(
        "parking_chatbot.supervisor.nodes._get_llm",
        side_effect=RuntimeError("LLM path reached"),
    ):
        with pytest.raises(RuntimeError, match="LLM path reached"):
            await supervisor_node(state)
