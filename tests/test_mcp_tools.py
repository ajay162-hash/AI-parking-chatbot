"""Unit tests for MCP server tool functions.

Each tool function is imported directly and called without going through the
MCP protocol stack — this keeps tests fast and deterministic.

External dependencies (ParkingDB, LangChain tool objects, PII filter) are
mocked or patched per-test.  Async tools are exercised as ordinary coroutines
thanks to ``asyncio_mode = "auto"`` in ``pyproject.toml``.

DB isolation note
-----------------
The two async tools call ``_get_db()`` which resolves ``get_settings().sqlite_path``.
We patch ``parking_chatbot.mcp.server._get_db`` at the call site to return an
``AsyncMock`` — so no real file is opened and the production database is never
touched by these unit tests.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from parking_chatbot.models import (
    ParkingSpace,
    Reservation,
    ReservationStatus,
    SpaceStatus,
    SpaceType,
    UserDetails,
)
from parking_chatbot.mcp.server import (
    check_availability_tool,
    get_reservation_status_tool,
    list_parking_spaces_tool,
    search_parking_info_tool,
)

_UTC = timezone.utc


# ---------------------------------------------------------------------------
# Shared fixture helpers
# ---------------------------------------------------------------------------


def _make_space(
    space_id: str = "A-01",
    status: SpaceStatus = SpaceStatus.AVAILABLE,
    notes: str | None = None,
) -> ParkingSpace:
    return ParkingSpace(
        space_id=space_id,
        zone="A",
        space_type=SpaceType.STANDARD,
        status=status,
        price_per_hour=2.50,
        floor=1,
        notes=notes,
    )


def _make_reservation(reservation_id: str = "RES-001") -> Reservation:
    return Reservation(
        reservation_id=reservation_id,
        user_details=UserDetails(name="Alice", surname="Smith", car_number="AB12CDE"),
        space_id="A-01",
        start_time=datetime(2030, 6, 1, 10, 0, tzinfo=_UTC),
        end_time=datetime(2030, 6, 1, 12, 0, tzinfo=_UTC),
        status=ReservationStatus.APPROVED,
    )


@pytest.fixture()
def mock_db() -> AsyncMock:
    """AsyncMock that stands in for a real ParkingDB instance."""
    db = AsyncMock()
    db.init_schema = AsyncMock()
    db.get_reservation = AsyncMock(return_value=None)
    db.list_parking_spaces = AsyncMock(return_value=[])
    return db


# ---------------------------------------------------------------------------
# Tool 1: search_parking_info_tool
# ---------------------------------------------------------------------------


class TestSearchParkingInfoTool:
    """Delegates entirely to the existing LangChain tool — no DB involved."""

    def test_happy_path_returns_tool_output(self):
        with patch("parking_chatbot.mcp.server.search_parking_info") as mock_tool:
            mock_tool.invoke.return_value = "Parking opens at 6am."
            result = search_parking_info_tool(query="opening hours")
        assert result == "Parking opens at 6am."

    def test_invoke_called_with_correct_dict(self):
        with patch("parking_chatbot.mcp.server.search_parking_info") as mock_tool:
            mock_tool.invoke.return_value = "ok"
            search_parking_info_tool(query="opening hours")
        mock_tool.invoke.assert_called_once_with(
            {"query": "opening hours", "category": None}
        )

    def test_category_forwarded(self):
        with patch("parking_chatbot.mcp.server.search_parking_info") as mock_tool:
            mock_tool.invoke.return_value = "£2.50/hr"
            search_parking_info_tool(query="price", category="pricing")
        call_dict = mock_tool.invoke.call_args[0][0]
        assert call_dict["category"] == "pricing"

    def test_no_results_message_propagated(self):
        with patch("parking_chatbot.mcp.server.search_parking_info") as mock_tool:
            mock_tool.invoke.return_value = "No relevant information found for that query."
            result = search_parking_info_tool(query="pizza")
        assert "No relevant" in result

    def test_error_string_propagated(self):
        with patch("parking_chatbot.mcp.server.search_parking_info") as mock_tool:
            mock_tool.invoke.return_value = "Knowledge base search failed: oops"
            result = search_parking_info_tool(query="test")
        assert "failed" in result.lower()


# ---------------------------------------------------------------------------
# Tool 2: check_availability_tool
# ---------------------------------------------------------------------------


class TestCheckAvailabilityTool:
    """Delegates entirely to the existing LangChain tool — no DB involved."""

    def test_happy_path_returns_tool_output(self):
        with patch("parking_chatbot.mcp.server.check_availability") as mock_tool:
            mock_tool.invoke.return_value = '[{"space_id": "A-01"}]'
            result = check_availability_tool(
                start_time="2030-06-01T10:00:00+00:00",
                end_time="2030-06-01T12:00:00+00:00",
            )
        assert "A-01" in result

    def test_invoke_called_with_correct_dict(self):
        with patch("parking_chatbot.mcp.server.check_availability") as mock_tool:
            mock_tool.invoke.return_value = "ok"
            check_availability_tool(
                start_time="2030-06-01T10:00:00+00:00",
                end_time="2030-06-01T12:00:00+00:00",
            )
        mock_tool.invoke.assert_called_once_with(
            {
                "start_time": "2030-06-01T10:00:00+00:00",
                "end_time": "2030-06-01T12:00:00+00:00",
                "space_type": None,
            }
        )

    def test_space_type_forwarded(self):
        with patch("parking_chatbot.mcp.server.check_availability") as mock_tool:
            mock_tool.invoke.return_value = "[]"
            check_availability_tool(
                start_time="2030-06-01T10:00:00+00:00",
                end_time="2030-06-01T12:00:00+00:00",
                space_type="EV_CHARGING",
            )
        call_dict = mock_tool.invoke.call_args[0][0]
        assert call_dict["space_type"] == "EV_CHARGING"

    def test_no_spaces_message_propagated(self):
        with patch("parking_chatbot.mcp.server.check_availability") as mock_tool:
            mock_tool.invoke.return_value = "No spaces available for the requested period."
            result = check_availability_tool(
                start_time="2030-06-01T10:00:00+00:00",
                end_time="2030-06-01T12:00:00+00:00",
            )
        assert "No spaces" in result


# ---------------------------------------------------------------------------
# Tool 3: get_reservation_status_tool
# ---------------------------------------------------------------------------


class TestGetReservationStatusTool:
    async def test_found_returns_valid_json(self, mock_db):
        mock_db.get_reservation.return_value = _make_reservation("RES-XYZ")
        with patch("parking_chatbot.mcp.server._get_db", return_value=mock_db):
            result = await get_reservation_status_tool("RES-XYZ")
        data = json.loads(result)
        assert data["reservation_id"] == "RES-XYZ"
        assert data["space_id"] == "A-01"
        assert data["status"] == "APPROVED"

    async def test_all_expected_fields_present(self, mock_db):
        mock_db.get_reservation.return_value = _make_reservation("RES-FIELDS")
        with patch("parking_chatbot.mcp.server._get_db", return_value=mock_db):
            result = await get_reservation_status_tool("RES-FIELDS")
        data = json.loads(result)
        for field in (
            "reservation_id",
            "space_id",
            "user_name",
            "user_surname",
            "car_number",
            "start_time",
            "end_time",
            "status",
            "created_at",
        ):
            assert field in data, f"Missing field: {field}"

    async def test_not_found_returns_message(self, mock_db):
        mock_db.get_reservation.return_value = None
        with patch("parking_chatbot.mcp.server._get_db", return_value=mock_db):
            result = await get_reservation_status_tool("MISSING-ID")
        assert "No reservation found" in result
        assert "MISSING-ID" in result

    async def test_strips_whitespace_from_id(self, mock_db):
        mock_db.get_reservation.return_value = None
        with patch("parking_chatbot.mcp.server._get_db", return_value=mock_db):
            await get_reservation_status_tool("  RES-001  ")
        mock_db.get_reservation.assert_called_once_with("RES-001")

    async def test_pii_filter_is_called_on_output(self, mock_db):
        """get_pii_filter().filter() must be called once with the raw JSON string."""
        mock_db.get_reservation.return_value = _make_reservation("RES-PII")
        sentinel = '{"pii": "redacted"}'
        mock_filter = MagicMock()
        mock_filter.filter.return_value = sentinel
        with patch("parking_chatbot.mcp.server._get_db", return_value=mock_db):
            with patch("parking_chatbot.mcp.server.get_pii_filter", return_value=mock_filter):
                result = await get_reservation_status_tool("RES-PII")
        mock_filter.filter.assert_called_once()
        assert result == sentinel

    async def test_db_exception_returns_error_string(self, mock_db):
        mock_db.get_reservation.side_effect = RuntimeError("DB is locked")
        with patch("parking_chatbot.mcp.server._get_db", return_value=mock_db):
            result = await get_reservation_status_tool("BAD-ID")
        assert "Reservation lookup failed" in result
        assert "DB is locked" in result

    async def test_init_schema_called_before_query(self, mock_db):
        mock_db.get_reservation.return_value = None
        with patch("parking_chatbot.mcp.server._get_db", return_value=mock_db):
            await get_reservation_status_tool("RES-999")
        mock_db.init_schema.assert_awaited_once()


# ---------------------------------------------------------------------------
# Tool 4: list_parking_spaces_tool
# ---------------------------------------------------------------------------


class TestListParkingSpacesTool:
    async def test_returns_json_array_for_all_spaces(self, mock_db):
        mock_db.list_parking_spaces.return_value = [
            _make_space("A-01"),
            _make_space("A-02"),
        ]
        with patch("parking_chatbot.mcp.server._get_db", return_value=mock_db):
            result = await list_parking_spaces_tool()
        data = json.loads(result)
        assert len(data) == 2
        assert data[0]["space_id"] == "A-01"
        assert data[1]["space_id"] == "A-02"

    async def test_filters_by_valid_status(self, mock_db):
        mock_db.list_parking_spaces.return_value = [_make_space("B-01")]
        with patch("parking_chatbot.mcp.server._get_db", return_value=mock_db):
            result = await list_parking_spaces_tool(status="AVAILABLE")
        mock_db.list_parking_spaces.assert_called_once_with(status=SpaceStatus.AVAILABLE)
        data = json.loads(result)
        assert data[0]["space_id"] == "B-01"

    async def test_status_filter_is_case_insensitive(self, mock_db):
        mock_db.list_parking_spaces.return_value = []
        with patch("parking_chatbot.mcp.server._get_db", return_value=mock_db):
            await list_parking_spaces_tool(status="available")
        mock_db.list_parking_spaces.assert_called_once_with(status=SpaceStatus.AVAILABLE)

    async def test_invalid_status_returns_error_with_valid_values(self, mock_db):
        with patch("parking_chatbot.mcp.server._get_db", return_value=mock_db):
            result = await list_parking_spaces_tool(status="FLYING")
        assert "Unknown status" in result
        assert "FLYING" in result
        assert "AVAILABLE" in result

    async def test_no_spaces_returns_message(self, mock_db):
        mock_db.list_parking_spaces.return_value = []
        with patch("parking_chatbot.mcp.server._get_db", return_value=mock_db):
            result = await list_parking_spaces_tool()
        assert result == "No spaces found."

    async def test_all_space_fields_present_in_output(self, mock_db):
        mock_db.list_parking_spaces.return_value = [_make_space("E-01")]
        with patch("parking_chatbot.mcp.server._get_db", return_value=mock_db):
            result = await list_parking_spaces_tool()
        data = json.loads(result)
        for field in (
            "space_id",
            "zone",
            "space_type",
            "status",
            "price_per_hour",
            "floor",
            "notes",
        ):
            assert field in data[0], f"Missing field: {field}"

    async def test_pii_filter_is_called_on_output(self, mock_db):
        """get_pii_filter().filter() must be called once before returning."""
        mock_db.list_parking_spaces.return_value = [_make_space("C-01")]
        sentinel = "FILTERED_OUTPUT"
        mock_filter = MagicMock()
        mock_filter.filter.return_value = sentinel
        with patch("parking_chatbot.mcp.server._get_db", return_value=mock_db):
            with patch("parking_chatbot.mcp.server.get_pii_filter", return_value=mock_filter):
                result = await list_parking_spaces_tool()
        mock_filter.filter.assert_called_once()
        assert result == sentinel

    async def test_email_in_notes_redacted_by_real_filter(self, mock_db):
        """Real regex PII filter must redact an email address in the notes field."""
        space = _make_space("D-01", notes="Contact: ops@parking.com for issues")
        mock_db.list_parking_spaces.return_value = [space]
        with patch("parking_chatbot.mcp.server._get_db", return_value=mock_db):
            result = await list_parking_spaces_tool()
        assert "[EMAIL]" in result
        assert "ops@parking.com" not in result

    async def test_db_exception_returns_error_string(self, mock_db):
        mock_db.list_parking_spaces.side_effect = RuntimeError("connection refused")
        with patch("parking_chatbot.mcp.server._get_db", return_value=mock_db):
            result = await list_parking_spaces_tool()
        assert "Space listing failed" in result
        assert "connection refused" in result

    async def test_init_schema_called_before_query(self, mock_db):
        mock_db.list_parking_spaces.return_value = []
        with patch("parking_chatbot.mcp.server._get_db", return_value=mock_db):
            await list_parking_spaces_tool()
        mock_db.init_schema.assert_awaited_once()
