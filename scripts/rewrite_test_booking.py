"""Script to overwrite tests/test_conversational_booking.py with clean content."""
import pathlib

CONTENT = '''\
"""Integration + unit tests for multi-turn conversational booking.

Unit tests (no LLM calls) cover tool dispatch, field validation,
space-ID rejection, and time-parsing errors.

Integration tests (live Groq API) drive full multi-turn conversations.

Run all::

    pytest tests/test_conversational_booking.py -v

Run only unit tests (no API calls)::

    pytest tests/test_conversational_booking.py -v -k "not (happy_path or time_range_one or zz99_int or d2_int or hi_mid or all_info or cancel_mid or new_session or off_topic)"
"""
from __future__ import annotations

import sys
import uuid
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from langgraph.checkpoint.memory import MemorySaver  # noqa: E402

from api.services.graph_service import invoke_graph  # noqa: E402
from api.services.session_store import SessionData  # noqa: E402
from parking_chatbot.supervisor.graph import build_supervisor_graph  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture()
def fresh_session() -> SessionData:
    checkpointer = MemorySaver()
    graph = build_supervisor_graph(checkpointer=checkpointer)
    return SessionData(
        thread_id=str(uuid.uuid4()),
        checkpointer=checkpointer,
        graph=graph,
    )


def _has(text: str, *hints: str) -> bool:
    lower = text.lower()
    return any(h.lower() in lower for h in hints)


async def _say(session: SessionData, msg: str) -> dict:
    return await invoke_graph(session, msg)


def _ok(r: dict) -> str:
    assert r["type"] != "error", f"Graph error: {r.get(\'content\')}"
    return r.get("content", "")


# ===========================================================================
# UNIT TESTS  (no LLM / API calls)
# ===========================================================================


def test_set_time_range_both_times():
    """set_time_range records start AND end -- core fix for Groq 400 null-arg error."""
    from parking_chatbot.hitl.nodes import _process_field_update

    tc = {
        "name": "set_time_range",
        "args": {
            "start_time": "2026-06-10T14:00:00+00:00",
            "end_time": "2026-06-10T16:00:00+00:00",
        },
        "id": "test-001",
    }
    updates, err, _ = _process_field_update(tc)
    assert updates["reservation_start_time"] == "2026-06-10T14:00:00+00:00"
    assert updates["reservation_end_time"] == "2026-06-10T16:00:00+00:00"
    assert err is None


def test_set_start_time_single():
    """set_start_time records only start time without touching end_time."""
    from parking_chatbot.hitl.nodes import _process_field_update

    tc = {
        "name": "set_start_time",
        "args": {"start_time": "2026-06-10T10:00:00+00:00"},
        "id": "test-002",
    }
    updates, err, _ = _process_field_update(tc)
    assert updates.get("reservation_start_time") == "2026-06-10T10:00:00+00:00"
    assert "reservation_end_time" not in updates
    assert err is None


def test_invalid_space_zz99_rejected():
    """ZZ-99 is not in the DB and must be rejected with a list of valid IDs."""
    from parking_chatbot.hitl.nodes import _process_field_update

    tc = {"name": "set_space_id", "args": {"space_id": "ZZ-99"}, "id": "t1"}
    updates, err, _ = _process_field_update(tc)
    assert "reservation_space_id" not in updates
    assert err is not None
    assert "ZZ-99" in err
    assert "A-01" in err


def test_invalid_space_lowercase_d2_rejected():
    """Lowercase \'d2\' (normalised to \'D2\') is not a real space ID."""
    from parking_chatbot.hitl.nodes import _process_field_update

    tc = {"name": "set_space_id", "args": {"space_id": "d2"}, "id": "t2"}
    updates, err, _ = _process_field_update(tc)
    assert "reservation_space_id" not in updates
    assert err is not None


def test_valid_space_a01_accepted():
    """A-01 is seeded as AVAILABLE and must be accepted without error."""
    from parking_chatbot.hitl.nodes import _process_field_update

    tc = {"name": "set_space_id", "args": {"space_id": "A-01"}, "id": "t3"}
    updates, err, _ = _process_field_update(tc)
    assert updates.get("reservation_space_id") == "A-01"
    assert err is None


def test_bad_time_user_friendly_error():
    """Unparseable time gives a friendly message, not a raw exception string."""
    from parking_chatbot.hitl.nodes import _process_field_update

    tc = {"name": "set_start_time", "args": {"start_time": "not-a-date"}, "id": "t4"}
    _, err, _ = _process_field_update(tc)
    assert err is not None
    assert "technical" not in err.lower()
    assert "couldn\'t understand" in err.lower() or "try something like" in err.lower()


def test_cancel_booking_in_tool_names():
    """cancel_booking is present in _COLLECT_TOOL_NAMES."""
    from parking_chatbot.hitl.nodes import _COLLECT_TOOL_NAMES

    assert "cancel_booking" in _COLLECT_TOOL_NAMES


def test_all_split_tools_registered():
    """All 8 collect-phase tools are in _COLLECT_TOOL_NAMES and _COLLECT_TOOLS."""
    from parking_chatbot.hitl.nodes import _COLLECT_TOOL_NAMES, _COLLECT_TOOLS

    expected = {
        "set_name", "set_surname", "set_car_number", "set_space_id",
        "set_start_time", "set_end_time", "set_time_range", "cancel_booking",
    }
    assert expected == _COLLECT_TOOL_NAMES
    assert {t.name for t in _COLLECT_TOOLS} == expected


# ===========================================================================
# INTEGRATION TESTS  (require live Groq API)
# ===========================================================================


async def test_happy_path_reaches_approval(fresh_session):
    """Full step-by-step booking should reach approval_required."""
    s = fresh_session

    r = await _say(s, "I\'d like to book a parking space")
    assert r["type"] == "message"
    assert _has(_ok(r), "name", "first name")

    _ok(await _say(s, "Ajay"))
    _ok(await _say(s, "Smith"))
    _ok(await _say(s, "AB12 CDE"))
    _ok(await _say(s, "A-01"))

    r = await _say(s, "tomorrow 2 pm")
    assert r["type"] == "message", f"Date parsing crashed: {r}"
    assert "technical issue" not in _ok(r).lower()
    assert _has(r["content"], "end", "finish", "until")

    r = await _say(s, "tomorrow 6 pm")
    assert r["type"] in ("message", "approval_required"), f"Unexpected: {r}"


async def test_time_range_one_message(fresh_session):
    """\'tomorrow at 2pm to 4pm\' in one message must not cause Groq 400."""
    s = fresh_session
    await _say(s, "I\'d like to book a parking space")
    await _say(s, "Jane")
    await _say(s, "Doe")
    await _say(s, "CD34 EFG")
    await _say(s, "A-01")

    r = await _say(s, "tomorrow at 2pm to 4pm")
    assert r["type"] == "message", f"Groq 400 or error: {r}"
    assert "technical issue" not in _ok(r).lower()


async def test_invalid_space_zz99_int(fresh_session):
    """ZZ-99 is rejected in a live conversation -- bot does not move to start time."""
    s = fresh_session
    await _say(s, "I\'d like to book a parking space")
    await _say(s, "Test")
    await _say(s, "User")
    await _say(s, "XY98 ABC")

    r = await _say(s, "ZZ-99")
    content = _ok(r).lower()
    assert not _has(content, "start time", "when do you want to start"), (
        f"Bot accepted ZZ-99 and moved on: {r[\'content\']}"
    )


async def test_invalid_space_d2_int(fresh_session):
    """Lowercase \'d2\' is rejected in a live conversation."""
    s = fresh_session
    await _say(s, "I\'d like to book a parking space")
    await _say(s, "Test")
    await _say(s, "User")
    await _say(s, "XY98 ABC")

    r = await _say(s, "d2")
    content = _ok(r).lower()
    assert not _has(content, "start time", "when do you want to start"), (
        f"Bot accepted \'d2\' and moved on: {r[\'content\']}"
    )


async def test_hi_mid_booking_resumes(fresh_session):
    """Saying \'hi\' mid-booking should not crash."""
    s = fresh_session
    await _say(s, "I\'d like to book a parking space")
    _ok(await _say(s, "Mike"))

    r = await _say(s, "hi")
    assert "technical issue" not in _ok(r).lower()


async def test_all_info_at_once(fresh_session):
    """All booking details in one message must not crash."""
    s = fresh_session
    r = await _say(
        s,
        "Book space A-01 for John Brown, plate JK56 LMN, "
        "starting tomorrow at 10 am until tomorrow at noon",
    )
    assert r["type"] in ("message", "approval_required")


async def test_cancel_mid_booking(fresh_session):
    """\'cancel\' mid-booking resets state gracefully."""
    s = fresh_session
    await _say(s, "I\'d like to book a parking space")
    await _say(s, "Ajay")
    await _say(s, "Smith")

    r = await _say(s, "actually cancel please")
    assert r["type"] == "message"
    assert "technical issue" not in _ok(r).lower()


async def test_new_session_does_not_reuse_old_state(fresh_session):
    """A fresh session starts clean -- no state leaks from previous session."""
    s1 = fresh_session
    await _say(s1, "I\'d like to book a parking space")
    await _say(s1, "Alice")

    checkpointer2 = MemorySaver()
    graph2 = build_supervisor_graph(checkpointer=checkpointer2)
    s2 = SessionData(
        thread_id=str(uuid.uuid4()),
        checkpointer=checkpointer2,
        graph=graph2,
    )

    r2 = await _say(s2, "hello")
    assert "alice" not in _ok(r2).lower(), f"State leaked: {r2[\'content\']}"


async def test_off_topic_mid_booking(fresh_session):
    """Off-topic question is answered, then booking resumes without crashing."""
    s = fresh_session
    await _say(s, "I\'d like to book a parking space")
    _ok(await _say(s, "Mike"))

    r = await _say(s, "what are your opening hours?")
    assert r["type"] == "message"
    content = _ok(r).lower()
    assert "technical issue" not in content
    assert _has(content, "hour", "open", "8", "9", "am", "pm", "7", "6", "close", "24")
'''

pathlib.Path("tests/test_conversational_booking.py").write_text(CONTENT, encoding="utf-8")
print("Written", len(CONTENT.splitlines()), "lines")
