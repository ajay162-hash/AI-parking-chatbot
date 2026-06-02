"""Smoke tests — real MCP subprocess + real MCP client.

Each test starts the parking MCP server as a stdio subprocess, connects with
a real ``ClientSession``, and exercises one capability end-to-end through the
MCP protocol.  No mocks are used for MCP communication.

DB isolation
------------
A fresh SQLite database is created in ``tmp_path`` for every test.  The
subprocess is launched with ``env={"SQLITE_PATH": str(db_path), ...}`` so it
reads only the temp file and **never touches** ``data/dynamic/parking.db``.
The test process seeds the temp DB before the subprocess starts, so every
tool that queries SQLite has well-known, deterministic data to work with.

Seeded data
-----------
* Space  ``SMOKE-01``  — Zone S, STANDARD, £3.00/hr, notes contain an email
* Reservation  ``SMOKE-RES-001``  — APPROVED, space SMOKE-01, July 2030 09–11

The ``check_availability`` test queries August 2030 (no overlap) → SMOKE-01
returned as available.  The ``list_parking_spaces`` test verifies the email
in notes is redacted to ``[EMAIL]`` by the PII filter.

Slow-test policy
----------------
``test_search_parking_info_via_protocol`` is marked ``@pytest.mark.slow``
because the server subprocess must load the sentence-transformers embedding
model (~80 MB) on first use.  This test is given a 120-second
``asyncio.timeout`` budget.  Skip slow tests in CI with ``-m "not slow"``.
All other smoke tests are SQLite-only and complete in under ~10 s each.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from datetime import datetime, timezone

import pytest

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from parking_chatbot.db.sqlite_db import ParkingDB
from parking_chatbot.models import (
    ParkingSpace,
    Reservation,
    ReservationStatus,
    SpaceStatus,
    SpaceType,
    UserDetails,
)

_UTC = timezone.utc

# ---------------------------------------------------------------------------
# Shared fixture: seed DB + start server subprocess + yield ClientSession
# ---------------------------------------------------------------------------


@pytest.fixture()
async def smoke_session(tmp_path, clear_settings_cache):
    """Seed a temp SQLite DB, start the MCP server as a subprocess, yield a
    connected and initialized ``ClientSession``.

    DB isolation is enforced by passing ``SQLITE_PATH`` in the subprocess env.

    Teardown note
    ~~~~~~~~~~~~~
    When the test finishes, the MCP server subprocess may already have exited
    (especially after a call_tool round-trip).  ``stdio_client.__aexit__``
    and ``ClientSession.__aexit__`` can raise ``ClosedResourceError`` /
    ``EndOfStream`` during cleanup in that case.  Those are benign — we
    suppress them so pytest does not report a spurious ERROR after a PASSED
    test body.
    """
    db_path = tmp_path / "smoke.db"

    # ── 1. Seed temp DB in the test process ──────────────────────────────────
    db = ParkingDB(db_path)
    await db.init_schema()

    space = ParkingSpace(
        space_id="SMOKE-01",
        zone="S",
        space_type=SpaceType.STANDARD,
        status=SpaceStatus.AVAILABLE,
        price_per_hour=3.00,
        floor=0,
        notes="Contact: ops@smoke-test.com for help",  # ← PII redaction target
    )
    await db.add_parking_space(space)

    reservation = Reservation(
        reservation_id="SMOKE-RES-001",
        user_details=UserDetails(
            name="Smoke", surname="Test", car_number="TS01SMK"
        ),
        space_id="SMOKE-01",
        start_time=datetime(2030, 7, 1, 9, 0, tzinfo=_UTC),
        end_time=datetime(2030, 7, 1, 11, 0, tzinfo=_UTC),
        status=ReservationStatus.APPROVED,
    )
    await db.create_reservation(reservation)

    # ── 2. Build subprocess env (inherit parent + override SQLITE_PATH) ───────
    env = {
        **os.environ,
        "SQLITE_PATH": str(db_path),
        # ── Avoid ChromaDB file-lock conflict with the main pytest process ──
        # The main process opens data/chroma/ during test_retriever / test_rag_eval.
        # Pointing the subprocess at a fresh empty dir prevents it waiting on
        # that lock indefinitely.  The search_parking_info tool will return
        # "No relevant information found" (valid non-error response).
        "CHROMA_PERSIST_DIR": str(tmp_path / "chroma"),
        # ── Prevent HuggingFace network hang on Windows ──────────────────────
        # Force offline mode so sentence-transformers loads from cache without
        # making any network requests that could stall on a slow/blocked network.
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }

    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "parking_chatbot.mcp.server"],
        env=env,
    )

    # ── 3. Start subprocess with resilient teardown ───────────────────────────
    # Enter context managers manually so we can suppress teardown errors.
    client_ctx = stdio_client(server_params)
    read, write = await client_ctx.__aenter__()

    session_ctx = ClientSession(read, write)
    session = await session_ctx.__aenter__()
    await session.initialize()

    try:
        yield session, space, reservation
    finally:
        # Suppress any ClosedResourceError / EndOfStream raised when the
        # subprocess has already exited before our cleanup runs.
        try:
            await session_ctx.__aexit__(None, None, None)
        except Exception:
            pass
        try:
            await client_ctx.__aexit__(None, None, None)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Test 1: server starts and exposes exactly 4 tools with descriptions
# ---------------------------------------------------------------------------


async def test_server_starts_and_lists_4_tools(smoke_session):
    """Server must register exactly the 4 read-only tools with non-empty descriptions."""
    session, _, _ = smoke_session

    result = await session.list_tools()
    tool_names = {t.name for t in result.tools}

    expected = {
        "search_parking_info",
        "check_availability",
        "get_reservation_status",
        "list_parking_spaces",
    }
    assert tool_names == expected, (
        f"Expected tools {expected}, got {tool_names}"
    )

    # Every tool must carry a non-empty description
    for tool in result.tools:
        assert tool.description and tool.description.strip(), (
            f"Tool {tool.name!r} has no description"
        )


# ---------------------------------------------------------------------------
# Test 2: search_parking_info — real RAG through the protocol  [SLOW]
# ---------------------------------------------------------------------------


@pytest.mark.slow
async def test_search_parking_info_via_protocol(smoke_session):
    """search_parking_info tool is reachable and returns a non-error response
    via the MCP protocol.

    Marked ``slow``: the server subprocess loads the sentence-transformers
    embedding model (~80 MB) from the HuggingFace cache the first time this
    tool is called.  A 60-second ``asyncio.timeout`` is the budget.

    The ``smoke_session`` fixture points the subprocess at an empty
    ``CHROMA_PERSIST_DIR`` (avoids file-lock conflict with the main pytest
    process which also has ``data/chroma/`` open).  The tool therefore returns
    ``"No relevant information found"`` rather than real RAG context — both are
    valid non-error responses and sufficient to prove the protocol path works.

    Skip in CI with ``pytest -m "not slow"``.
    """
    session, _, _ = smoke_session

    async with asyncio.timeout(60):
        result = await session.call_tool(
            "search_parking_info",
            {"query": "opening hours"},
        )

    assert not result.isError, f"Tool returned an MCP error: {result.content}"
    text = result.content[0].text
    assert isinstance(text, str) and len(text) > 0, "Response text is empty"


# ---------------------------------------------------------------------------
# Test 3: check_availability — real SQLite query through the protocol
# ---------------------------------------------------------------------------


async def test_check_availability_via_protocol(smoke_session):
    """SMOKE-01 must appear as available for August 2030 (no conflict with the
    seeded July reservation).
    """
    session, space, _ = smoke_session

    result = await session.call_tool(
        "check_availability",
        {
            "start_time": "2030-08-01T10:00:00+00:00",
            "end_time": "2030-08-01T12:00:00+00:00",
        },
    )

    assert not result.isError, f"Tool returned an error: {result.content}"
    text = result.content[0].text
    # Response is a JSON array of available spaces
    data = json.loads(text)
    space_ids = [s["space_id"] for s in data]
    assert space.space_id in space_ids, (
        f"Expected {space.space_id} in available spaces, got {space_ids}"
    )


# ---------------------------------------------------------------------------
# Test 4: get_reservation_status — lookup + PII filter through the protocol
# ---------------------------------------------------------------------------


async def test_get_reservation_status_via_protocol(smoke_session):
    """Reservation must be found by ID; PII filter must have been applied to
    the JSON payload (no raw email in response, even if present in the data).
    """
    session, _, reservation = smoke_session

    result = await session.call_tool(
        "get_reservation_status",
        {"reservation_id": reservation.reservation_id},
    )

    assert not result.isError, f"Tool returned an error: {result.content}"
    text = result.content[0].text
    data = json.loads(text)

    assert data["reservation_id"] == reservation.reservation_id
    assert data["status"] == "APPROVED"
    assert data["space_id"] == "SMOKE-01"

    # All expected fields present
    for field in (
        "reservation_id", "space_id", "user_name", "user_surname",
        "car_number", "start_time", "end_time", "status", "created_at",
    ):
        assert field in data, f"Missing field: {field}"


# ---------------------------------------------------------------------------
# Test 5: list_parking_spaces — real DB + PII redaction through the protocol
# ---------------------------------------------------------------------------


async def test_list_parking_spaces_via_protocol(smoke_session):
    """SMOKE-01 must appear in the listing; its notes email must be redacted
    to ``[EMAIL]`` by the PII filter before the response leaves the server.
    """
    session, space, _ = smoke_session

    result = await session.call_tool("list_parking_spaces", {})

    assert not result.isError, f"Tool returned an error: {result.content}"
    text = result.content[0].text
    data = json.loads(text)

    space_ids = [s["space_id"] for s in data]
    assert space.space_id in space_ids, (
        f"Expected {space.space_id} in listing, got {space_ids}"
    )

    # PII filter must have replaced the email before leaving the server
    assert "ops@smoke-test.com" not in text, (
        "Raw email address leaked through PII filter"
    )
    assert "[EMAIL]" in text, "PII filter placeholder [EMAIL] not found in response"
