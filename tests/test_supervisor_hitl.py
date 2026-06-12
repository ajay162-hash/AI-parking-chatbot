"""Integration tests for supervisor → HITL booking path (M11).

Strategy
--------
* Real supervisor graph compiled with a fresh ``MemorySaver`` per test.
* Real SQLite DB seeded with one AVAILABLE space.
* Supervisor LLM mocked via ``patch("parking_chatbot.supervisor.nodes._get_llm")``.
* HITL collect LLM mocked via ``patch("parking_chatbot.hitl.nodes._get_collect_llm")``.
* All graph calls use ``await graph.ainvoke()`` — supervisor_node is async.
* Resumes use ``await graph.ainvoke(Command(resume=...), config)``.
* In this LangGraph version ``ainvoke()`` returns normally with an
  ``__interrupt__`` key rather than raising ``GraphInterrupt``; the interrupt
  payload lives in ``get_state(config).tasks[0].interrupts[0].value``.

Tests
-----
INTERRUPT PROPAGATION
    Supervisor routes to HITL; graph pauses at approval_node; interrupt
    payload and sub-graph state fields are inspectable.

APPROVE PATH (full, through supervisor)
    Collection → validate → availability → interrupt → approve → DB write.
    Booking ID in message; PII filtered; DB record status APPROVED.

REFUSE PATH (no retry)
    Collection → interrupt → refuse → no DB write; ``booking_retry_pending``
    set to ``True`` in checkpointed state after the closing pass.

REFUSE + RETRY THROUGH SUPERVISOR (critical Stage 2 regression)
    After refusal, user sends "please try again" on the same thread.
    Supervisor SHORT-CIRCUITS (LLM not called), ``booking_retry_pending``
    is cleared, HITL reaches interrupt again with original fields intact.
    A second approve writes exactly one DB record.

NO DUPLICATE DB WRITE
    Interrupt/resume boundary: one and only one reservation written.
"""

from __future__ import annotations

import asyncio
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphInterrupt
from langgraph.types import Command

from parking_chatbot.config import get_settings
from parking_chatbot.db.sqlite_db import ParkingDB
from parking_chatbot.models import ParkingSpace, ReservationStatus, SpaceStatus, SpaceType
from parking_chatbot.supervisor.graph import build_supervisor_graph

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SPACE_ID = "SV-HI-01"
_START = "2030-08-01T10:00:00+00:00"
_END   = "2030-08-01T12:00:00+00:00"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _cfg(thread_id: str | None = None) -> dict:
    return {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}


def _transfer_msg(tool_name: str, reason: str = "routing") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{
            "id": f"call_{uuid.uuid4().hex[:8]}",
            "name": tool_name,
            "args": {"reason": reason},
            "type": "tool_call",
        }],
    )


def _plain_ai(content: str) -> AIMessage:
    return AIMessage(content=content, tool_calls=[])


def _fill_all_fields_msg(space_id: str = _SPACE_ID) -> AIMessage:
    """Collect LLM response that fills all six reservation fields using split tools.

    The non-empty ``content`` prevents ``collect_node`` from making a
    follow-up LLM call (which would exhaust the mock's side_effect list).
    """
    msg = AIMessage(
        content="All details recorded.",  # suppress follow-up call
        tool_calls=[
            {"id": f"call_{uuid.uuid4().hex[:8]}", "name": "set_name",
             "args": {"name": "Alice"}, "type": "tool_call"},
            {"id": f"call_{uuid.uuid4().hex[:8]}", "name": "set_surname",
             "args": {"surname": "Smith"}, "type": "tool_call"},
            {"id": f"call_{uuid.uuid4().hex[:8]}", "name": "set_car_number",
             "args": {"car_number": "AB12CDE"}, "type": "tool_call"},
            {"id": f"call_{uuid.uuid4().hex[:8]}", "name": "set_space_id",
             "args": {"space_id": space_id}, "type": "tool_call"},
            {"id": f"call_{uuid.uuid4().hex[:8]}", "name": "set_time_range",
             "args": {"start_time": _START, "end_time": _END}, "type": "tool_call"},
        ],
    )
    return msg


def _mock_supervisor_llm(*responses: AIMessage) -> MagicMock:
    m = MagicMock()
    m.ainvoke = AsyncMock(side_effect=list(responses))
    return m


def _mock_collect_llm(*responses: AIMessage) -> MagicMock:
    m = MagicMock()
    m.invoke = MagicMock(side_effect=list(responses))
    return m


def _extract_interrupt_payload(graph, config: dict) -> dict:
    """Return the interrupt payload from the paused graph's first task."""
    snapshot = graph.get_state(config)
    for task in snapshot.tasks:
        for intr in getattr(task, "interrupts", ()):
            return getattr(intr, "value", intr)
    raise AssertionError(
        f"No interrupt found. next={snapshot.next}, "
        f"values={list(snapshot.values.keys())}"
    )


async def _run_to_interrupt_async(graph, initial_input: dict, config: dict):
    """Invoke the supervisor graph until it pauses at an interrupt.

    Works with both LangGraph behaviours:
    * Old (< 0.2): ``ainvoke`` raises ``GraphInterrupt``.
    * New (>= 0.2): ``ainvoke`` returns normally with ``__interrupt__`` key.

    Returns
    -------
    tuple[dict | None, dict]
        ``(return_value, interrupt_payload)``
    """
    result = None
    try:
        result = await graph.ainvoke(initial_input, config)
    except GraphInterrupt:
        pass

    payload = _extract_interrupt_payload(graph, config)
    return result, payload


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------


@pytest.fixture()
def supervisor_hitl_env(tmp_path, monkeypatch, clear_settings_cache):
    """Supervisor graph + isolated SQLite seeded with one AVAILABLE space."""
    db_path = tmp_path / "sv_hitl.db"
    monkeypatch.setenv("SQLITE_PATH", str(db_path))
    get_settings.cache_clear()

    db = ParkingDB(db_path)
    asyncio.run(db.init_schema())
    asyncio.run(db.add_parking_space(ParkingSpace(
        space_id=_SPACE_ID,
        zone="H",
        space_type=SpaceType.STANDARD,
        status=SpaceStatus.AVAILABLE,
        price_per_hour=4.0,
    )))

    checkpointer = MemorySaver()
    graph = build_supervisor_graph(checkpointer=checkpointer)
    return graph, db


# ---------------------------------------------------------------------------
# A: Interrupt propagation
# ---------------------------------------------------------------------------


class TestInterruptPropagation:
    async def test_booking_intent_reaches_interrupt(self, supervisor_hitl_env):
        """Supervisor routes to HITL; graph pauses at approval_node."""
        graph, _ = supervisor_hitl_env
        config = _cfg()

        sv_llm = _mock_supervisor_llm(_transfer_msg("transfer_to_hitl_agent"))
        col_llm = _mock_collect_llm(_fill_all_fields_msg())

        with (
            patch("parking_chatbot.supervisor.nodes._get_llm", return_value=sv_llm),
            patch("parking_chatbot.hitl.nodes._get_collect_llm", return_value=col_llm),
        ):
            _result, payload = await _run_to_interrupt_async(
                graph,
                {"messages": [HumanMessage("I want to book SV-HI-01.")]},
                config,
            )

        assert payload is not None
        assert payload.get("reservation_id") is not None

    async def test_interrupt_payload_has_reservation_fields(self, supervisor_hitl_env):
        """Interrupt payload exposes all collected reservation details."""
        graph, _ = supervisor_hitl_env
        config = _cfg()

        sv_llm = _mock_supervisor_llm(_transfer_msg("transfer_to_hitl_agent"))
        col_llm = _mock_collect_llm(_fill_all_fields_msg())

        with (
            patch("parking_chatbot.supervisor.nodes._get_llm", return_value=sv_llm),
            patch("parking_chatbot.hitl.nodes._get_collect_llm", return_value=col_llm),
        ):
            _, payload = await _run_to_interrupt_async(
                graph,
                {"messages": [HumanMessage("Book SV-HI-01 for me.")]},
                config,
            )

        assert payload["name"] == "Alice"
        assert payload["surname"] == "Smith"
        assert payload["car_number"] == "AB12CDE"
        assert payload["space_id"] == _SPACE_ID
        assert payload["reservation_id"] is not None

    async def test_sub_graph_state_has_collection_fields(self, supervisor_hitl_env):
        """After interrupt, sub-graph state is accessible via subgraphs=True."""
        graph, _ = supervisor_hitl_env
        config = _cfg()

        sv_llm = _mock_supervisor_llm(_transfer_msg("transfer_to_hitl_agent"))
        col_llm = _mock_collect_llm(_fill_all_fields_msg())

        with (
            patch("parking_chatbot.supervisor.nodes._get_llm", return_value=sv_llm),
            patch("parking_chatbot.hitl.nodes._get_collect_llm", return_value=col_llm),
        ):
            await _run_to_interrupt_async(
                graph,
                {"messages": [HumanMessage("Book SV-HI-01.")]},
                config,
            )

        snap = graph.get_state(config, subgraphs=True)
        sub_state = snap.tasks[0].state.values
        assert sub_state.get("user_name") == "Alice"
        assert sub_state.get("user_surname") == "Smith"
        assert sub_state.get("user_car_number") == "AB12CDE"
        assert sub_state.get("pending_reservation_id") is not None


# ---------------------------------------------------------------------------
# B: Approve path (full, through supervisor)
# ---------------------------------------------------------------------------


class TestApprovePathThroughSupervisor:
    async def test_approve_writes_reservation_to_db(self, supervisor_hitl_env):
        """After approve, DB contains one APPROVED reservation."""
        graph, db = supervisor_hitl_env
        config = _cfg()

        sv_llm = _mock_supervisor_llm(_transfer_msg("transfer_to_hitl_agent"))
        col_llm = _mock_collect_llm(_fill_all_fields_msg())

        with (
            patch("parking_chatbot.supervisor.nodes._get_llm", return_value=sv_llm),
            patch("parking_chatbot.hitl.nodes._get_collect_llm", return_value=col_llm),
        ):
            _, payload = await _run_to_interrupt_async(
                graph,
                {"messages": [HumanMessage("Book SV-HI-01 please.")]},
                config,
            )
            pending_id = payload["reservation_id"]
            await graph.ainvoke(Command(resume={"decision": "approve"}), config)

        saved = await db.get_reservation(pending_id)
        assert saved is not None
        assert saved.status == ReservationStatus.APPROVED
        assert saved.reservation_id == pending_id

    async def test_approve_confirmation_contains_booking_id(self, supervisor_hitl_env):
        """Confirmation message to user contains the booking UUID."""
        graph, _ = supervisor_hitl_env
        config = _cfg()

        sv_llm = _mock_supervisor_llm(_transfer_msg("transfer_to_hitl_agent"))
        col_llm = _mock_collect_llm(_fill_all_fields_msg())

        with (
            patch("parking_chatbot.supervisor.nodes._get_llm", return_value=sv_llm),
            patch("parking_chatbot.hitl.nodes._get_collect_llm", return_value=col_llm),
        ):
            _, payload = await _run_to_interrupt_async(
                graph,
                {"messages": [HumanMessage("Book SV-HI-01.")]},
                config,
            )
            pending_id = payload["reservation_id"]
            final = await graph.ainvoke(Command(resume={"decision": "approve"}), config)

        ai_texts = [m.content for m in final.get("messages", [])
                    if isinstance(m, AIMessage) and m.content]
        assert any(pending_id in t for t in ai_texts), (
            f"Booking ID {pending_id!r} not found in messages: {ai_texts}"
        )

    async def test_approve_pii_filtered_from_message(self, supervisor_hitl_env):
        """Car registration plate must not appear in the user-facing message."""
        graph, _ = supervisor_hitl_env
        config = _cfg()

        sv_llm = _mock_supervisor_llm(_transfer_msg("transfer_to_hitl_agent"))
        col_llm = _mock_collect_llm(_fill_all_fields_msg())

        with (
            patch("parking_chatbot.supervisor.nodes._get_llm", return_value=sv_llm),
            patch("parking_chatbot.hitl.nodes._get_collect_llm", return_value=col_llm),
        ):
            await _run_to_interrupt_async(
                graph,
                {"messages": [HumanMessage("Book SV-HI-01.")]},
                config,
            )
            final = await graph.ainvoke(Command(resume={"decision": "approve"}), config)

        ai_texts = [m.content for m in final.get("messages", [])
                    if isinstance(m, AIMessage) and m.content]
        assert not any("AB12CDE" in t for t in ai_texts), (
            "Car plate AB12CDE must be PII-filtered from user-facing messages"
        )


# ---------------------------------------------------------------------------
# C: Refuse path (no retry)
# ---------------------------------------------------------------------------


class TestRefusePathThroughSupervisor:
    async def test_refuse_no_db_write(self, supervisor_hitl_env):
        """Refuse leaves the DB empty."""
        graph, db = supervisor_hitl_env
        config = _cfg()

        sv_llm = _mock_supervisor_llm(_transfer_msg("transfer_to_hitl_agent"))
        col_llm = _mock_collect_llm(_fill_all_fields_msg())

        with (
            patch("parking_chatbot.supervisor.nodes._get_llm", return_value=sv_llm),
            patch("parking_chatbot.hitl.nodes._get_collect_llm", return_value=col_llm),
        ):
            await _run_to_interrupt_async(
                graph,
                {"messages": [HumanMessage("Book SV-HI-01.")]},
                config,
            )
            await graph.ainvoke(
                Command(resume={"decision": "refuse", "reason": "test refusal"}),
                config,
            )

        reservations = await db.list_reservations()
        assert len(reservations) == 0, "No reservation should be written on refuse"

    async def test_refuse_sets_booking_retry_pending(self, supervisor_hitl_env):
        """After refuse + closing pass, booking_retry_pending=True in state."""
        graph, _ = supervisor_hitl_env
        config = _cfg()

        sv_llm = _mock_supervisor_llm(_transfer_msg("transfer_to_hitl_agent"))
        col_llm = _mock_collect_llm(_fill_all_fields_msg())

        with (
            patch("parking_chatbot.supervisor.nodes._get_llm", return_value=sv_llm),
            patch("parking_chatbot.hitl.nodes._get_collect_llm", return_value=col_llm),
        ):
            await _run_to_interrupt_async(
                graph,
                {"messages": [HumanMessage("Book SV-HI-01.")]},
                config,
            )
            await graph.ainvoke(
                Command(resume={"decision": "refuse", "reason": "test"}),
                config,
            )

        snapshot = graph.get_state(config)
        assert snapshot.values.get("booking_retry_pending") is True

    async def test_refuse_decline_message_in_final_state(self, supervisor_hitl_env):
        """Refusal message is present in the final state messages."""
        graph, _ = supervisor_hitl_env
        config = _cfg()

        sv_llm = _mock_supervisor_llm(_transfer_msg("transfer_to_hitl_agent"))
        col_llm = _mock_collect_llm(_fill_all_fields_msg())

        with (
            patch("parking_chatbot.supervisor.nodes._get_llm", return_value=sv_llm),
            patch("parking_chatbot.hitl.nodes._get_collect_llm", return_value=col_llm),
        ):
            await _run_to_interrupt_async(
                graph,
                {"messages": [HumanMessage("Book SV-HI-01.")]},
                config,
            )
            final = await graph.ainvoke(
                Command(resume={"decision": "refuse", "reason": "suspicious activity"}),
                config,
            )

        ai_texts = [m.content.lower() for m in final.get("messages", [])
                    if isinstance(m, AIMessage) and m.content]
        assert any(
            "declined" in t or "refused" in t or "unable" in t or "not" in t
            for t in ai_texts
        ), f"Expected a decline message; got: {ai_texts}"


# ---------------------------------------------------------------------------
# D: Refuse + retry through supervisor (critical Stage 2 regression)
# ---------------------------------------------------------------------------


class TestRefuseAndRetryThroughSupervisor:
    async def test_short_circuit_fires_supervisor_llm_not_called(
        self, supervisor_hitl_env
    ):
        """On the retry turn, supervisor LLM is NOT called (short-circuit path)."""
        graph, _ = supervisor_hitl_env
        config = _cfg()

        sv_llm = _mock_supervisor_llm(_transfer_msg("transfer_to_hitl_agent"))
        col_llm = _mock_collect_llm(
            _fill_all_fields_msg(),          # Turn 1: collect all fields
            _plain_ai("Details confirmed."), # Turn 2: retry collect pass
        )

        with (
            patch("parking_chatbot.supervisor.nodes._get_llm", return_value=sv_llm),
            patch("parking_chatbot.hitl.nodes._get_collect_llm", return_value=col_llm),
        ):
            # Turn 1: book → interrupt
            await _run_to_interrupt_async(
                graph,
                {"messages": [HumanMessage("Book SV-HI-01.")]},
                config,
            )
            # Refuse
            await graph.ainvoke(
                Command(resume={"decision": "refuse", "reason": "test"}),
                config,
            )
            calls_after_refuse = sv_llm.ainvoke.call_count  # should be 1

            # Turn 2: retry — supervisor must short-circuit, NOT call LLM
            await _run_to_interrupt_async(
                graph,
                {"messages": [HumanMessage("please try again")]},
                config,
            )

        assert sv_llm.ainvoke.call_count == calls_after_refuse, (
            f"Supervisor LLM should not be called on retry turn "
            f"(got {sv_llm.ainvoke.call_count - calls_after_refuse} extra calls)"
        )

    async def test_booking_retry_pending_cleared_after_short_circuit(
        self, supervisor_hitl_env
    ):
        """booking_retry_pending is cleared in state after the short-circuit fires."""
        graph, _ = supervisor_hitl_env
        config = _cfg()

        sv_llm = _mock_supervisor_llm(_transfer_msg("transfer_to_hitl_agent"))
        col_llm = _mock_collect_llm(
            _fill_all_fields_msg(),
            _plain_ai("Details confirmed."),
        )

        with (
            patch("parking_chatbot.supervisor.nodes._get_llm", return_value=sv_llm),
            patch("parking_chatbot.hitl.nodes._get_collect_llm", return_value=col_llm),
        ):
            await _run_to_interrupt_async(
                graph,
                {"messages": [HumanMessage("Book SV-HI-01.")]},
                config,
            )
            await graph.ainvoke(
                Command(resume={"decision": "refuse", "reason": "test"}), config
            )
            await _run_to_interrupt_async(
                graph,
                {"messages": [HumanMessage("please try again")]},
                config,
            )

        snapshot = graph.get_state(config)
        pending_flag = snapshot.values.get("booking_retry_pending")
        assert not pending_flag, (
            f"booking_retry_pending should be cleared after short-circuit; got {pending_flag!r}"
        )

    async def test_retry_reaches_interrupt_with_original_fields(
        self, supervisor_hitl_env
    ):
        """After retry, HITL reaches interrupt again with original fields preserved."""
        graph, _ = supervisor_hitl_env
        config = _cfg()

        sv_llm = _mock_supervisor_llm(_transfer_msg("transfer_to_hitl_agent"))
        col_llm = _mock_collect_llm(
            _fill_all_fields_msg(),
            _plain_ai("Confirmed, proceeding with same details."),
        )

        with (
            patch("parking_chatbot.supervisor.nodes._get_llm", return_value=sv_llm),
            patch("parking_chatbot.hitl.nodes._get_collect_llm", return_value=col_llm),
        ):
            await _run_to_interrupt_async(
                graph,
                {"messages": [HumanMessage("Book SV-HI-01.")]},
                config,
            )
            await graph.ainvoke(
                Command(resume={"decision": "refuse", "reason": "test"}), config
            )
            _, retry_payload = await _run_to_interrupt_async(
                graph,
                {"messages": [HumanMessage("please try again")]},
                config,
            )

        assert retry_payload["name"] == "Alice"
        assert retry_payload["surname"] == "Smith"
        assert retry_payload["car_number"] == "AB12CDE"
        assert retry_payload["space_id"] == _SPACE_ID
        assert retry_payload["reservation_id"] is not None

    async def test_retry_approve_writes_exactly_one_db_record(
        self, supervisor_hitl_env
    ):
        """Full refuse → retry → approve: exactly one APPROVED reservation in DB."""
        graph, db = supervisor_hitl_env
        config = _cfg()

        sv_llm = _mock_supervisor_llm(_transfer_msg("transfer_to_hitl_agent"))
        col_llm = _mock_collect_llm(
            _fill_all_fields_msg(),
            _plain_ai("Confirmed."),
        )

        with (
            patch("parking_chatbot.supervisor.nodes._get_llm", return_value=sv_llm),
            patch("parking_chatbot.hitl.nodes._get_collect_llm", return_value=col_llm),
        ):
            await _run_to_interrupt_async(
                graph,
                {"messages": [HumanMessage("Book SV-HI-01.")]},
                config,
            )
            await graph.ainvoke(
                Command(resume={"decision": "refuse", "reason": "test"}), config
            )
            assert len(await db.list_reservations()) == 0

            _, retry_payload = await _run_to_interrupt_async(
                graph,
                {"messages": [HumanMessage("please try again")]},
                config,
            )
            retry_pending_id = retry_payload["reservation_id"]

            await graph.ainvoke(Command(resume={"decision": "approve"}), config)

        reservations = await db.list_reservations()
        assert len(reservations) == 1, (
            f"Expected exactly 1 reservation; got {len(reservations)}"
        )
        assert reservations[0].status == ReservationStatus.APPROVED
        assert reservations[0].reservation_id == retry_pending_id


# ---------------------------------------------------------------------------
# E: No duplicate DB write
# ---------------------------------------------------------------------------


class TestNoDuplicateDbWrite:
    async def test_create_reservation_called_exactly_once(self, supervisor_hitl_env):
        """DB write happens once even though approval_node re-executes on resume."""
        graph, db = supervisor_hitl_env
        config = _cfg()

        sv_llm = _mock_supervisor_llm(_transfer_msg("transfer_to_hitl_agent"))
        col_llm = _mock_collect_llm(_fill_all_fields_msg())

        with (
            patch("parking_chatbot.supervisor.nodes._get_llm", return_value=sv_llm),
            patch("parking_chatbot.hitl.nodes._get_collect_llm", return_value=col_llm),
        ):
            await _run_to_interrupt_async(
                graph,
                {"messages": [HumanMessage("Book SV-HI-01.")]},
                config,
            )

        assert len(await db.list_reservations()) == 0

        with (
            patch("parking_chatbot.supervisor.nodes._get_llm", return_value=sv_llm),
            patch("parking_chatbot.hitl.nodes._get_collect_llm", return_value=col_llm),
        ):
            await graph.ainvoke(Command(resume={"decision": "approve"}), config)

        reservations = await db.list_reservations()
        assert len(reservations) == 1, (
            f"create_reservation must be called exactly once; found {len(reservations)} records"
        )
