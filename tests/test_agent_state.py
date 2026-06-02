"""Tests for agent/state.py."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from parking_chatbot.agent.state import (
    AgentState,
    booking_complete,
    has_reservation_period,
    has_user_details,
    initial_state,
)


# ---------------------------------------------------------------------------
# initial_state
# ---------------------------------------------------------------------------


def test_initial_state_returns_dict():
    s = initial_state()
    assert isinstance(s, dict)


def test_initial_state_messages_empty():
    s = initial_state()
    assert s["messages"] == []


def test_initial_state_intent_unknown():
    s = initial_state()
    assert s["intent"] == "unknown"


def test_initial_state_retrieved_context_empty():
    s = initial_state()
    assert s["retrieved_context"] == ""


def test_initial_state_optional_fields_none():
    s = initial_state()
    for field in (
        "user_name",
        "user_surname",
        "user_car_number",
        "reservation_space_id",
        "reservation_start_time",
        "reservation_end_time",
        "reservation_id",
        "error",
    ):
        assert s[field] is None, f"Expected {field} to be None"


# ---------------------------------------------------------------------------
# has_user_details
# ---------------------------------------------------------------------------


def test_has_user_details_false_when_empty():
    s = initial_state()
    assert has_user_details(s) is False


def test_has_user_details_false_when_partial():
    s = initial_state()
    s["user_name"] = "Alice"
    assert has_user_details(s) is False


def test_has_user_details_true_when_all_set():
    s = initial_state()
    s["user_name"] = "Alice"
    s["user_surname"] = "Smith"
    s["user_car_number"] = "AB12CDE"
    assert has_user_details(s) is True


# ---------------------------------------------------------------------------
# has_reservation_period
# ---------------------------------------------------------------------------


def test_has_reservation_period_false_when_empty():
    s = initial_state()
    assert has_reservation_period(s) is False


def test_has_reservation_period_false_partial():
    s = initial_state()
    s["reservation_start_time"] = "2026-06-01T10:00:00+00:00"
    assert has_reservation_period(s) is False


def test_has_reservation_period_true_when_both_set():
    s = initial_state()
    s["reservation_start_time"] = "2026-06-01T10:00:00+00:00"
    s["reservation_end_time"] = "2026-06-01T12:00:00+00:00"
    assert has_reservation_period(s) is True


# ---------------------------------------------------------------------------
# booking_complete
# ---------------------------------------------------------------------------


def test_booking_complete_false_when_empty():
    s = initial_state()
    assert booking_complete(s) is False


def test_booking_complete_false_missing_space_id():
    s = initial_state()
    s["user_name"] = "Bob"
    s["user_surname"] = "Jones"
    s["user_car_number"] = "XY21ABC"
    s["reservation_start_time"] = "2026-06-01T09:00:00+00:00"
    s["reservation_end_time"] = "2026-06-01T11:00:00+00:00"
    assert booking_complete(s) is False


def test_booking_complete_true_when_all_ready():
    s = initial_state()
    s["user_name"] = "Bob"
    s["user_surname"] = "Jones"
    s["user_car_number"] = "XY21ABC"
    s["reservation_start_time"] = "2026-06-01T09:00:00+00:00"
    s["reservation_end_time"] = "2026-06-01T11:00:00+00:00"
    s["reservation_space_id"] = "A-01"
    assert booking_complete(s) is True


# ---------------------------------------------------------------------------
# add_messages reducer (LangGraph behaviour)
# ---------------------------------------------------------------------------


def test_messages_field_accepts_langchain_messages():
    s = initial_state()
    s["messages"] = [HumanMessage(content="Hello"), AIMessage(content="Hi there!")]
    assert len(s["messages"]) == 2
    assert s["messages"][0].content == "Hello"
