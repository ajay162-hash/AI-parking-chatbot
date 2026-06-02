"""Tests for M5 HITL nodes: availability_node, approval_node,
approved_node, refused_node.

Key tests
---------
* availability_node correctly gates the approve path.
* approval_node payload contains REAL (unredacted) car_number.
* approval_node has ZERO side effects before interrupt().
* approval_node does NOT modify pending_reservation_id.
* approved_node calls save_reservation EXACTLY ONCE on the approve path.
* pending_reservation_id is unchanged across the interrupt → resume cycle.
* Double-booking guard in approved_node prevents stale slot writes.
* PII filter applied to user-facing messages only (not approver payload).
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from langchain_core.messages import AIMessage
from langgraph.errors import GraphInterrupt

from parking_chatbot.hitl.nodes import (
    approval_node,
    approved_node,
    availability_node,
    refused_node,
)
from parking_chatbot.hitl.state import HitlState
from parking_chatbot.models import (
    ParkingSpace,
    ReservationStatus,
    SpaceStatus,
    SpaceType,
)

# ---------------------------------------------------------------------------
# Shared fixtures / helpers
# ---------------------------------------------------------------------------

_PENDING_ID = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"

_FULL_STATE: HitlState = {
    "messages": [],
    "user_name": "Alice",
    "user_surname": "Smith",
    "user_car_number": "AB12 CDE",
    "reservation_space_id": "A-01",
    "reservation_start_time": "2026-06-10T10:00:00+00:00",
    "reservation_end_time": "2026-06-10T12:00:00+00:00",
    "pending_reservation_id": _PENDING_ID,
    "available_alternatives": None,
    "approval_decision": None,
    "refusal_reason": None,
    "collect_error": None,
}


def _make_space(space_id: str = "A-01", space_type: SpaceType = SpaceType.STANDARD) -> ParkingSpace:
    return ParkingSpace(
        space_id=space_id,
        zone=space_id.split("-")[0],
        space_type=space_type,
        status=SpaceStatus.AVAILABLE,
        price_per_hour=3.0,
    )


def _mock_db(available_spaces: list[ParkingSpace], requested_space: ParkingSpace | None = None):
    """Return a MagicMock ParkingDB with configured async methods."""
    db = MagicMock()
    db.init_schema = AsyncMock()
    db.get_available_spaces = AsyncMock(return_value=available_spaces)
    db.get_parking_space = AsyncMock(return_value=requested_space)
    db.create_reservation = AsyncMock()
    return db


# ===========================================================================
# availability_node
# ===========================================================================


def test_availability_node_proceeds_when_space_available(monkeypatch):
    """Requested space in available list → no error, no alternatives set."""
    db = _mock_db(
        available_spaces=[_make_space("A-01")],
        requested_space=_make_space("A-01"),
    )
    monkeypatch.setattr("parking_chatbot.hitl.nodes.ParkingDB", lambda path: db)

    result = availability_node(_FULL_STATE)

    assert result.get("collect_error") is None
    assert result.get("available_alternatives") is None


def test_availability_node_clears_space_id_when_unavailable(monkeypatch):
    """Requested space NOT in list → reservation_space_id cleared."""
    alt = _make_space("B-02")
    db = _mock_db(
        available_spaces=[alt],
        requested_space=_make_space("A-01"),
    )
    monkeypatch.setattr("parking_chatbot.hitl.nodes.ParkingDB", lambda path: db)

    result = availability_node(_FULL_STATE)

    assert result.get("reservation_space_id") is None


def test_availability_node_sets_error_and_alternatives_when_unavailable(monkeypatch):
    """Unavailable space → collect_error set, available_alternatives JSON set."""
    alt = _make_space("B-02")
    db = _mock_db(
        available_spaces=[alt],
        requested_space=_make_space("A-01"),
    )
    monkeypatch.setattr("parking_chatbot.hitl.nodes.ParkingDB", lambda path: db)

    result = availability_node(_FULL_STATE)

    assert result.get("collect_error") is not None
    assert "A-01" in result["collect_error"]

    alts = json.loads(result["available_alternatives"])
    assert any(sp["space_id"] == "B-02" for sp in alts)


def test_availability_node_no_alternatives_when_nothing_free(monkeypatch):
    """Space unavailable AND no alternatives → collect_error set, alts None."""
    db = _mock_db(
        available_spaces=[],  # nothing available at all
        requested_space=_make_space("A-01"),
    )
    monkeypatch.setattr("parking_chatbot.hitl.nodes.ParkingDB", lambda path: db)

    result = availability_node(_FULL_STATE)

    assert result.get("collect_error") is not None
    assert result.get("available_alternatives") is None


def test_availability_node_prefers_same_type_alternatives(monkeypatch):
    """Alternatives list puts same-type spaces first."""
    compact_alt = _make_space("C-01", SpaceType.COMPACT)
    standard_alt = _make_space("B-02", SpaceType.STANDARD)  # same type as A-01
    db = _mock_db(
        available_spaces=[compact_alt, standard_alt],
        requested_space=_make_space("A-01", SpaceType.STANDARD),
    )
    monkeypatch.setattr("parking_chatbot.hitl.nodes.ParkingDB", lambda path: db)

    result = availability_node(_FULL_STATE)

    alts = json.loads(result["available_alternatives"])
    # Standard space B-02 should be first
    assert alts[0]["space_id"] == "B-02"


def test_availability_node_clears_pending_id_when_unavailable(monkeypatch):
    """pending_reservation_id cleared when space unavailable (validate_node regenerates)."""
    db = _mock_db(available_spaces=[_make_space("B-02")], requested_space=_make_space("A-01"))
    monkeypatch.setattr("parking_chatbot.hitl.nodes.ParkingDB", lambda path: db)

    result = availability_node(_FULL_STATE)

    assert result.get("pending_reservation_id") is None


# ===========================================================================
# approval_node
# ===========================================================================


def test_approval_node_interrupt_called_with_full_payload(monkeypatch):
    """interrupt() is called once with all reservation details."""
    with patch("parking_chatbot.hitl.nodes.interrupt") as mock_interrupt:
        mock_interrupt.return_value = {"decision": "approve"}
        approval_node(_FULL_STATE)

    mock_interrupt.assert_called_once()
    payload = mock_interrupt.call_args[0][0]

    assert payload["reservation_id"] == _PENDING_ID
    assert payload["name"] == "Alice"
    assert payload["surname"] == "Smith"
    assert payload["space_id"] == "A-01"
    assert "start_time" in payload
    assert "end_time" in payload


def test_approval_node_car_number_not_redacted_in_payload(monkeypatch):
    """Approver payload contains the REAL car_number (trusted internal role)."""
    with patch("parking_chatbot.hitl.nodes.interrupt") as mock_interrupt:
        mock_interrupt.return_value = {"decision": "approve"}
        approval_node(_FULL_STATE)

    payload = mock_interrupt.call_args[0][0]
    # Must be the raw plate, never a redaction token like [REG_PLATE]
    assert payload["car_number"] == "AB12 CDE"
    assert "[REG_PLATE]" not in str(payload["car_number"])


def test_approval_node_no_db_calls_before_interrupt(monkeypatch):
    """Zero DB interaction before interrupt() — complete side-effect free."""
    mock_db = _mock_db(available_spaces=[])
    monkeypatch.setattr("parking_chatbot.hitl.nodes.ParkingDB", lambda path: mock_db)

    # Simulate first execution: interrupt raises GraphInterrupt (graph suspends)
    with patch("parking_chatbot.hitl.nodes.interrupt", side_effect=GraphInterrupt(("pause",))):
        with pytest.raises(GraphInterrupt):
            approval_node(_FULL_STATE)

    # No DB method should have been touched
    mock_db.init_schema.assert_not_called()
    mock_db.get_available_spaces.assert_not_called()
    mock_db.create_reservation.assert_not_called()


def test_approval_node_returns_approve_decision(monkeypatch):
    """Resume with approve → approval_decision = 'approve'."""
    with patch("parking_chatbot.hitl.nodes.interrupt") as mock_interrupt:
        mock_interrupt.return_value = {"decision": "approve"}
        result = approval_node(_FULL_STATE)

    assert result["approval_decision"] == "approve"
    assert result.get("refusal_reason") is None


def test_approval_node_returns_refuse_decision_with_reason(monkeypatch):
    """Resume with refuse + reason → both fields set correctly."""
    with patch("parking_chatbot.hitl.nodes.interrupt") as mock_interrupt:
        mock_interrupt.return_value = {"decision": "refuse", "reason": "Duplicate booking"}
        result = approval_node(_FULL_STATE)

    assert result["approval_decision"] == "refuse"
    assert result["refusal_reason"] == "Duplicate booking"


def test_approval_node_defaults_to_refuse_on_missing_decision(monkeypatch):
    """Malformed resume value defaults to 'refuse' for safety."""
    with patch("parking_chatbot.hitl.nodes.interrupt") as mock_interrupt:
        mock_interrupt.return_value = {}  # no 'decision' key
        result = approval_node(_FULL_STATE)

    assert result["approval_decision"] == "refuse"


def test_approval_node_does_not_modify_pending_reservation_id(monkeypatch):
    """approval_node must NOT include pending_reservation_id in its return dict."""
    with patch("parking_chatbot.hitl.nodes.interrupt") as mock_interrupt:
        mock_interrupt.return_value = {"decision": "approve"}
        result = approval_node(_FULL_STATE)

    assert "pending_reservation_id" not in result, (
        "approval_node must never write pending_reservation_id — "
        "it is generated once in validate_node and must remain stable."
    )


# ===========================================================================
# approved_node
# ===========================================================================


def test_approved_node_writes_reservation_with_pending_id(monkeypatch):
    """DB record uses state['pending_reservation_id'] as the reservation UUID."""
    db = _mock_db(available_spaces=[_make_space("A-01")])
    monkeypatch.setattr("parking_chatbot.hitl.nodes.ParkingDB", lambda path: db)

    approved_node(_FULL_STATE)

    db.create_reservation.assert_called_once()
    saved: Any = db.create_reservation.call_args[0][0]
    assert saved.reservation_id == _PENDING_ID


def test_approved_node_save_called_exactly_once(monkeypatch):
    """create_reservation is called ONCE — no duplicates."""
    db = _mock_db(available_spaces=[_make_space("A-01")])
    monkeypatch.setattr("parking_chatbot.hitl.nodes.ParkingDB", lambda path: db)

    approved_node(_FULL_STATE)

    assert db.create_reservation.call_count == 1


def test_approved_node_writes_approved_status(monkeypatch):
    """Reservation persisted with APPROVED status, not PENDING."""
    db = _mock_db(available_spaces=[_make_space("A-01")])
    monkeypatch.setattr("parking_chatbot.hitl.nodes.ParkingDB", lambda path: db)

    approved_node(_FULL_STATE)

    saved = db.create_reservation.call_args[0][0]
    assert saved.status == ReservationStatus.APPROVED


def test_approved_node_returns_pii_filtered_message(monkeypatch):
    """Confirmation message for end user has car_number redacted."""
    db = _mock_db(available_spaces=[_make_space("A-01")])
    monkeypatch.setattr("parking_chatbot.hitl.nodes.ParkingDB", lambda path: db)

    result = approved_node(_FULL_STATE)

    msgs = result.get("messages", [])
    assert msgs, "approved_node must return at least one message"
    content = msgs[0].content
    # PII filter replaces car reg with [REG_PLATE]
    assert "[REG_PLATE]" in content
    # Raw plate must not leak into user-facing message
    assert "AB12 CDE" not in content


def test_approved_node_confirmation_includes_booking_id(monkeypatch):
    """Confirmation message includes the booking ID."""
    db = _mock_db(available_spaces=[_make_space("A-01")])
    monkeypatch.setattr("parking_chatbot.hitl.nodes.ParkingDB", lambda path: db)

    result = approved_node(_FULL_STATE)

    assert _PENDING_ID in result["messages"][0].content


def test_approved_node_double_booking_guard_no_db_write(monkeypatch):
    """If space became unavailable after approval, create_reservation NOT called."""
    db = _mock_db(available_spaces=[])  # slot now taken — nothing available
    monkeypatch.setattr("parking_chatbot.hitl.nodes.ParkingDB", lambda path: db)

    approved_node(_FULL_STATE)

    db.create_reservation.assert_not_called()


def test_approved_node_double_booking_guard_returns_error_state(monkeypatch):
    """Double-booking detected → collect_error set, approval_decision cleared."""
    db = _mock_db(available_spaces=[])
    monkeypatch.setattr("parking_chatbot.hitl.nodes.ParkingDB", lambda path: db)

    result = approved_node(_FULL_STATE)

    assert result.get("collect_error") is not None
    assert result.get("approval_decision") is None
    assert result.get("reservation_space_id") is None
    assert result.get("pending_reservation_id") is None


def test_approved_node_double_booking_message_is_pii_filtered(monkeypatch):
    """Error message from double-booking guard is also PII-filtered."""
    db = _mock_db(available_spaces=[])
    monkeypatch.setattr("parking_chatbot.hitl.nodes.ParkingDB", lambda path: db)

    result = approved_node(_FULL_STATE)

    msg = result["messages"][0].content
    assert "AB12 CDE" not in msg  # car reg not in error message


# ===========================================================================
# THE KEY TEST (Requirement #3):
# Resume doesn't duplicate side effects or change the reservation_id
# ===========================================================================


def test_no_duplicate_save_across_interrupt_resume(monkeypatch):
    """
    Simulates the full interrupt → resume cycle:

    1. approval_node (resumed) — verify:
       a. pending_reservation_id NOT in return dict (ID unchanged)
       b. No DB calls inside approval_node

    2. approved_node (after state merge) — verify:
       a. create_reservation called EXACTLY ONCE
       b. The reservation_id used == original pending_reservation_id
    """
    original_id = "stable-uuid-that-must-not-change"
    state = {**_FULL_STATE, "pending_reservation_id": original_id}

    # ── Step 1: approval_node (simulating resumed execution) ─────────────
    db_for_approval = _mock_db(available_spaces=[_make_space("A-01")])
    monkeypatch.setattr("parking_chatbot.hitl.nodes.ParkingDB", lambda path: db_for_approval)

    with patch("parking_chatbot.hitl.nodes.interrupt") as mock_interrupt:
        mock_interrupt.return_value = {"decision": "approve"}
        approval_result = approval_node(state)

    # pending_reservation_id must NOT appear in approval_node's output
    assert "pending_reservation_id" not in approval_result, (
        "approval_node must not touch pending_reservation_id"
    )
    # No DB writes during approval
    db_for_approval.create_reservation.assert_not_called()

    # ── Step 2: approved_node (after LangGraph merges state) ─────────────
    post_approval_state = {**state, **approval_result}  # simulate LangGraph merge

    db_for_approved = _mock_db(available_spaces=[_make_space("A-01")])
    monkeypatch.setattr("parking_chatbot.hitl.nodes.ParkingDB", lambda path: db_for_approved)

    approved_node(post_approval_state)

    # Exactly one DB write
    assert db_for_approved.create_reservation.call_count == 1, (
        "create_reservation must be called exactly once"
    )

    # The UUID used for the DB write is the original pending_reservation_id
    saved = db_for_approved.create_reservation.call_args[0][0]
    assert saved.reservation_id == original_id, (
        f"Expected reservation_id={original_id!r}, got {saved.reservation_id!r}"
    )


# ===========================================================================
# refused_node
# ===========================================================================


def test_refused_node_returns_pii_filtered_message():
    """Decline message has PII tokens redacted (no raw car_number)."""
    state: HitlState = {
        **_FULL_STATE,
        "refusal_reason": "Plate AB12 CDE is on the blocklist.",
    }
    result = refused_node(state)

    msgs = result.get("messages", [])
    assert msgs
    content = msgs[0].content
    assert "[REG_PLATE]" in content
    assert "AB12 CDE" not in content


def test_refused_node_includes_reason_when_provided():
    """If approver gave a reason, it appears in the decline message."""
    state: HitlState = {**_FULL_STATE, "refusal_reason": "Duplicate booking detected."}
    result = refused_node(state)

    content = result["messages"][0].content
    assert "Duplicate booking detected." in content


def test_refused_node_message_without_reason():
    """Decline message is still coherent when no reason given."""
    state: HitlState = {**_FULL_STATE, "refusal_reason": None}
    result = refused_node(state)

    content = result["messages"][0].content
    assert "declined" in content.lower()


def test_refused_node_resets_approval_decision():
    """approval_decision cleared to allow retry."""
    state: HitlState = {**_FULL_STATE, "approval_decision": "refuse"}
    result = refused_node(state)

    assert result["approval_decision"] is None


def test_refused_node_resets_refusal_reason():
    """refusal_reason cleared to None."""
    state: HitlState = {**_FULL_STATE, "refusal_reason": "Some reason"}
    result = refused_node(state)

    assert result["refusal_reason"] is None


def test_refused_node_clears_pending_reservation_id():
    """pending_reservation_id cleared so validate_node regenerates on retry."""
    result = refused_node(_FULL_STATE)

    assert result["pending_reservation_id"] is None


def test_refused_node_keeps_personal_details():
    """user_name, user_surname, user_car_number NOT cleared — avoid re-asking."""
    result = refused_node(_FULL_STATE)

    # These keys must not appear in the return dict with None values
    # (LangGraph only merges keys that are explicitly returned)
    for field in ("user_name", "user_surname", "user_car_number"):
        assert field not in result, (
            f"refused_node must not clear {field!r} — user should not re-enter it"
        )
