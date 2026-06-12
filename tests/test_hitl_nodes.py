"""Tests for parking_chatbot.hitl.nodes — collect_node and validate_node."""

from __future__ import annotations

import uuid
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from parking_chatbot.hitl.nodes import (
    _parse_utc,
    _process_field_update,
    collect_node,
    validate_node,
)
from parking_chatbot.hitl.state import HitlState, initial_hitl_state


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_VALID_STATE: HitlState = {
    "messages": [],
    "user_name": "Alice",
    "user_surname": "Smith",
    "user_car_number": "AB12 CDE",
    "reservation_space_id": "A-01",
    "reservation_start_time": "2026-06-10T10:00:00+00:00",
    "reservation_end_time": "2026-06-10T12:00:00+00:00",
}


def _make_ai_message(content: str = "What is your name?") -> AIMessage:
    return AIMessage(content=content)


def _make_ai_with_tool_call(args: dict[str, Any], tool_name: str = "set_name") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": tool_name,
                "args": args,
                "id": "call_test_001",
                "type": "tool_call",
            }
        ],
    )


def _make_mock_llm(response: AIMessage) -> MagicMock:
    mock = MagicMock()
    mock.invoke.return_value = response
    return mock


# ---------------------------------------------------------------------------
# _parse_utc  (unit tests for the local helper)
# ---------------------------------------------------------------------------


def test_parse_utc_valid_iso_string():
    dt = _parse_utc("2026-06-10T10:00:00+00:00")
    assert dt.tzinfo is not None


def test_parse_utc_non_utc_offset_converted():
    dt = _parse_utc("2026-06-10T11:00:00+01:00")
    assert dt.hour == 10  # converted to UTC


def test_parse_utc_naive_datetime_raises():
    with pytest.raises(ValueError, match="timezone-aware"):
        _parse_utc("2026-06-10T10:00:00")


def test_parse_utc_invalid_string_raises():
    with pytest.raises(ValueError):
        _parse_utc("not-a-date")


# ---------------------------------------------------------------------------
# _process_field_update
# ---------------------------------------------------------------------------


def _tc(args: dict[str, Any], tool_name: str = "set_name") -> dict[str, Any]:
    return {"name": tool_name, "args": args, "id": "call_x"}


def test_process_field_update_name_and_surname():
    updates, error, tm = _process_field_update(_tc({"name": "Alice", "surname": "Smith"}))
    assert updates["user_name"] == "Alice"
    assert updates["user_surname"] == "Smith"
    assert error is None
    assert isinstance(tm, ToolMessage)


def test_process_field_update_normalises_car_plate_to_uppercase():
    updates, error, tm = _process_field_update(_tc({"car_number": "ab12 cde"}))
    assert updates["user_car_number"] == "AB12 CDE"
    assert error is None


def test_process_field_update_rejects_invalid_car_plate():
    updates, error, tm = _process_field_update(_tc({"car_number": "!!!INVALID!!!"}))
    assert "user_car_number" not in updates
    assert error is not None
    assert "registration" in error.lower() or "car" in error.lower()


def test_process_field_update_valid_start_time():
    updates, error, _ = _process_field_update(
        _tc({"start_time": "2026-06-10T10:00:00+00:00"})
    )
    assert "reservation_start_time" in updates
    assert error is None


def test_process_field_update_naive_start_time_returns_error():
    updates, error, _ = _process_field_update(_tc({"start_time": "2026-06-10T10:00:00"}))
    assert "reservation_start_time" not in updates
    assert error is not None


def test_process_field_update_valid_end_time():
    updates, error, _ = _process_field_update(
        _tc({"end_time": "2026-06-10T12:00:00+00:00"})
    )
    assert "reservation_end_time" in updates
    assert error is None


def test_process_field_update_space_id_stripped():
    updates, error, _ = _process_field_update(_tc({"space_id": "  B-02  "}))
    assert updates["reservation_space_id"] == "B-02"
    assert error is None


def test_process_field_update_empty_space_id_returns_error():
    updates, error, _ = _process_field_update(_tc({"space_id": "   "}))
    assert "reservation_space_id" not in updates
    assert error is not None


def test_process_field_update_tool_message_has_correct_id():
    _, _, tm = _process_field_update(_tc({"name": "Bob"}))
    assert tm.tool_call_id == "call_x"


def test_process_field_update_multiple_fields_all_extracted():
    updates, error, _ = _process_field_update(_tc({
        "name": "Carol",
        "surname": "Jones",
        "car_number": "XY99 ZZZ",
        "space_id": "A-01",
        "start_time": "2026-06-10T09:00:00+00:00",
        "end_time": "2026-06-10T11:00:00+00:00",
    }))
    assert updates["user_name"] == "Carol"
    assert updates["user_surname"] == "Jones"
    assert updates["user_car_number"] == "XY99 ZZZ"
    assert updates["reservation_space_id"] == "A-01"
    assert "reservation_start_time" in updates
    assert "reservation_end_time" in updates
    assert error is None


# ---------------------------------------------------------------------------
# collect_node
# ---------------------------------------------------------------------------


def test_collect_node_appends_ai_message(monkeypatch):
    ai_response = _make_ai_message("What is your name?")
    monkeypatch.setattr(
        "parking_chatbot.hitl.nodes._get_collect_llm",
        lambda: _make_mock_llm(ai_response),
    )
    state = initial_hitl_state()
    state["messages"] = [HumanMessage(content="Hello, I want to book a space.")]
    result = collect_node(state)
    assert ai_response in result["messages"]


def test_collect_node_clears_collect_error_by_default(monkeypatch):
    monkeypatch.setattr(
        "parking_chatbot.hitl.nodes._get_collect_llm",
        lambda: _make_mock_llm(_make_ai_message()),
    )
    state = initial_hitl_state()
    state["collect_error"] = "some old error"
    result = collect_node(state)
    assert result["collect_error"] is None


def test_collect_node_extracts_name_and_surname_from_tool_call(monkeypatch):
    ai_response = _make_ai_with_tool_call({"name": "David", "surname": "Lee"})
    monkeypatch.setattr(
        "parking_chatbot.hitl.nodes._get_collect_llm",
        lambda: _make_mock_llm(ai_response),
    )
    state = initial_hitl_state()
    result = collect_node(state)
    assert result.get("user_name") == "David"
    assert result.get("user_surname") == "Lee"
    assert result.get("collect_error") is None


def test_collect_node_normalises_car_number(monkeypatch):
    ai_response = _make_ai_with_tool_call({"car_number": "ef56 ghi"}, tool_name="set_car_number")
    monkeypatch.setattr(
        "parking_chatbot.hitl.nodes._get_collect_llm",
        lambda: _make_mock_llm(ai_response),
    )
    state = initial_hitl_state()
    result = collect_node(state)
    assert result.get("user_car_number") == "EF56 GHI"


def test_collect_node_sets_error_for_invalid_plate(monkeypatch):
    ai_response = _make_ai_with_tool_call({"car_number": "!!"}, tool_name="set_car_number")
    monkeypatch.setattr(
        "parking_chatbot.hitl.nodes._get_collect_llm",
        lambda: _make_mock_llm(ai_response),
    )
    state = initial_hitl_state()
    result = collect_node(state)
    assert "user_car_number" not in result or result.get("user_car_number") is None
    assert result.get("collect_error") is not None


def test_collect_node_sets_error_for_naive_datetime(monkeypatch):
    ai_response = _make_ai_with_tool_call({"start_time": "2026-06-10T10:00:00"}, tool_name="set_start_time")
    monkeypatch.setattr(
        "parking_chatbot.hitl.nodes._get_collect_llm",
        lambda: _make_mock_llm(ai_response),
    )
    state = initial_hitl_state()
    result = collect_node(state)
    assert "reservation_start_time" not in result or result.get("reservation_start_time") is None
    assert result.get("collect_error") is not None


def test_collect_node_appends_tool_message_for_tool_call(monkeypatch):
    ai_response = _make_ai_with_tool_call({"name": "Eve"}, tool_name="set_name")
    monkeypatch.setattr(
        "parking_chatbot.hitl.nodes._get_collect_llm",
        lambda: _make_mock_llm(ai_response),
    )
    state = initial_hitl_state()
    result = collect_node(state)
    msgs = result["messages"]
    assert any(isinstance(m, ToolMessage) for m in msgs)


def test_collect_node_no_tool_message_when_no_tool_calls(monkeypatch):
    ai_response = _make_ai_message("Please tell me your name.")
    monkeypatch.setattr(
        "parking_chatbot.hitl.nodes._get_collect_llm",
        lambda: _make_mock_llm(ai_response),
    )
    state = initial_hitl_state()
    result = collect_node(state)
    assert not any(isinstance(m, ToolMessage) for m in result["messages"])


def test_collect_node_processes_only_first_tool_call(monkeypatch):
    """With split tools all tool calls in a response are processed (last write wins)."""
    ai_response = AIMessage(
        content="",
        tool_calls=[
            {"name": "set_name",    "args": {"name": "First"},    "id": "call_1", "type": "tool_call"},
            {"name": "set_surname", "args": {"surname": "Second"}, "id": "call_2", "type": "tool_call"},
        ],
    )
    monkeypatch.setattr(
        "parking_chatbot.hitl.nodes._get_collect_llm",
        lambda: _make_mock_llm(ai_response),
    )
    state = initial_hitl_state()
    result = collect_node(state)
    # Both tool calls processed — name from first call, surname from second
    assert result.get("user_name") == "First"
    assert result.get("user_surname") == "Second"
    monkeypatch.setattr(
        "parking_chatbot.hitl.nodes._get_collect_llm",
        lambda: _make_mock_llm(ai_response),
    )
    state = initial_hitl_state()
    result = collect_node(state)
    assert result.get("user_name") == "First"


# ---------------------------------------------------------------------------
# validate_node
# ---------------------------------------------------------------------------


def test_validate_node_happy_path_returns_uuid():
    result = validate_node(_VALID_STATE)
    assert result["collect_error"] is None
    reservation_id = result["pending_reservation_id"]
    assert reservation_id is not None
    # Must be a valid UUID
    uuid.UUID(reservation_id)


def test_validate_node_generates_different_ids_on_each_call():
    r1 = validate_node(_VALID_STATE)
    r2 = validate_node(_VALID_STATE)
    assert r1["pending_reservation_id"] != r2["pending_reservation_id"]


def test_validate_node_end_before_start_returns_error():
    state: HitlState = {
        **_VALID_STATE,
        "reservation_start_time": "2026-06-10T12:00:00+00:00",
        "reservation_end_time": "2026-06-10T10:00:00+00:00",  # before start
    }
    result = validate_node(state)
    assert result["collect_error"] is not None
    assert "after" in result["collect_error"].lower() or "end" in result["collect_error"].lower()
    assert result["pending_reservation_id"] is None


def test_validate_node_equal_start_end_returns_error():
    state: HitlState = {
        **_VALID_STATE,
        "reservation_start_time": "2026-06-10T10:00:00+00:00",
        "reservation_end_time": "2026-06-10T10:00:00+00:00",
    }
    result = validate_node(state)
    assert result["collect_error"] is not None
    assert result["pending_reservation_id"] is None


def test_validate_node_missing_space_id_returns_error():
    state: HitlState = {**_VALID_STATE, "reservation_space_id": ""}
    result = validate_node(state)
    assert result["collect_error"] is not None
    assert result["pending_reservation_id"] is None


def test_validate_node_missing_start_time_returns_error():
    state: HitlState = {**_VALID_STATE, "reservation_start_time": ""}
    result = validate_node(state)
    assert result["collect_error"] is not None
    assert result["pending_reservation_id"] is None


def test_validate_node_missing_end_time_returns_error():
    state: HitlState = {**_VALID_STATE, "reservation_end_time": None}
    result = validate_node(state)
    assert result["collect_error"] is not None
    assert result["pending_reservation_id"] is None


def test_validate_node_invalid_car_number_returns_error():
    """Defense-in-depth: validate_node catches plates that bypassed collect."""
    state: HitlState = {**_VALID_STATE, "user_car_number": "!!BADPLATE!!"}
    result = validate_node(state)
    assert result["collect_error"] is not None
    assert result["pending_reservation_id"] is None


def test_validate_node_missing_name_returns_error():
    state: HitlState = {**_VALID_STATE, "user_name": ""}
    result = validate_node(state)
    assert result["collect_error"] is not None
    assert result["pending_reservation_id"] is None


def test_validate_node_clears_collect_error_on_success():
    state: HitlState = {**_VALID_STATE, "collect_error": "some old error"}
    result = validate_node(state)
    assert result["collect_error"] is None


def test_validate_node_naive_datetime_returns_error():
    state: HitlState = {
        **_VALID_STATE,
        "reservation_start_time": "2026-06-10T10:00:00",  # no TZ
    }
    result = validate_node(state)
    assert result["collect_error"] is not None
    assert result["pending_reservation_id"] is None
