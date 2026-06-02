"""Tests for parking_chatbot.hitl.state."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage

from parking_chatbot.hitl.state import (
    HitlState,
    _COLLECTION_FIELDS,
    fields_complete,
    initial_hitl_state,
    missing_fields,
)


# ---------------------------------------------------------------------------
# initial_hitl_state
# ---------------------------------------------------------------------------


def test_initial_hitl_state_returns_dict():
    s = initial_hitl_state()
    assert isinstance(s, dict)


def test_initial_hitl_state_messages_empty():
    s = initial_hitl_state()
    assert s["messages"] == []


def test_initial_hitl_state_all_fields_none():
    s = initial_hitl_state()
    nullable = [
        "user_name", "user_surname", "user_car_number",
        "reservation_space_id", "reservation_start_time", "reservation_end_time",
        "pending_reservation_id", "available_alternatives",
        "approval_decision", "refusal_reason", "collect_error",
    ]
    for field in nullable:
        assert s[field] is None, f"Expected {field!r} to be None in initial state"


# ---------------------------------------------------------------------------
# missing_fields
# ---------------------------------------------------------------------------


def test_missing_fields_all_absent_on_empty_state():
    state: HitlState = {}
    result = missing_fields(state)
    assert len(result) == len(_COLLECTION_FIELDS)


def test_missing_fields_returns_only_unset():
    state: HitlState = {"user_name": "Alice", "user_surname": "Smith"}
    result = missing_fields(state)
    keys = [k for k, _ in result]
    assert "user_name" not in keys
    assert "user_surname" not in keys
    assert len(result) == len(_COLLECTION_FIELDS) - 2


def test_missing_fields_empty_when_all_set():
    state: HitlState = {
        "user_name": "Alice",
        "user_surname": "Smith",
        "user_car_number": "AB12 CDE",
        "reservation_space_id": "A-01",
        "reservation_start_time": "2026-06-10T10:00:00+00:00",
        "reservation_end_time": "2026-06-10T12:00:00+00:00",
    }
    assert missing_fields(state) == []


def test_missing_fields_treats_none_as_missing():
    state: HitlState = {"user_name": None}
    keys = [k for k, _ in missing_fields(state)]
    assert "user_name" in keys


def test_missing_fields_treats_empty_string_as_missing():
    state: HitlState = {"user_name": ""}
    keys = [k for k, _ in missing_fields(state)]
    assert "user_name" in keys


def test_missing_fields_returns_human_labels():
    result = missing_fields({})
    labels = [label for _, label in result]
    assert any("first name" in lbl for lbl in labels)
    assert any("surname" in lbl for lbl in labels)
    assert any("registration" in lbl for lbl in labels)


# ---------------------------------------------------------------------------
# fields_complete
# ---------------------------------------------------------------------------


def test_fields_complete_false_on_empty_state():
    assert fields_complete({}) is False


def test_fields_complete_false_when_partial():
    state: HitlState = {"user_name": "Bob"}
    assert fields_complete(state) is False


def test_fields_complete_true_when_all_present():
    state: HitlState = {
        "user_name": "Alice",
        "user_surname": "Smith",
        "user_car_number": "AB12 CDE",
        "reservation_space_id": "A-01",
        "reservation_start_time": "2026-06-10T10:00:00+00:00",
        "reservation_end_time": "2026-06-10T12:00:00+00:00",
    }
    assert fields_complete(state) is True


# ---------------------------------------------------------------------------
# HitlState messages uses add_messages reducer
# ---------------------------------------------------------------------------


def test_messages_field_has_add_messages_annotation():
    """messages must use the add_messages reducer so LangGraph appends correctly."""
    import typing

    hints = typing.get_type_hints(HitlState, include_extras=True)
    msg_hint = hints["messages"]
    # Annotated types expose __metadata__
    assert hasattr(msg_hint, "__metadata__"), (
        "messages field must be Annotated[list[BaseMessage], add_messages]"
    )


# ---------------------------------------------------------------------------
# HitlState optional fields accept None
# ---------------------------------------------------------------------------


def test_optional_approval_fields_accept_none():
    state: HitlState = {
        "approval_decision": None,
        "refusal_reason": None,
        "collect_error": None,
        "pending_reservation_id": None,
        "available_alternatives": None,
    }
    for k, v in state.items():
        assert v is None
