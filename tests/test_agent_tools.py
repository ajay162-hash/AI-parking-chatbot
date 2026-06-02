"""Tests for agent/tools.py.

All external I/O (SQLite, ChromaDB) is patched so tests run without live
databases or the embedding model being downloaded.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from parking_chatbot.agent.tools import (
    _parse_utc,
    check_availability,
    save_reservation_details,
    search_parking_info,
)
from parking_chatbot.guardrails.pii_filter import get_pii_filter
from parking_chatbot.models import ParkingSpace, SpaceStatus, SpaceType


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clear_caches():
    """Clear lru_cache singletons between tests."""
    from parking_chatbot.config import get_settings
    from parking_chatbot.rag.retriever import get_retriever

    get_settings.cache_clear()
    get_pii_filter.cache_clear()
    try:
        get_retriever.cache_clear()
    except Exception:
        pass
    yield
    get_settings.cache_clear()
    get_pii_filter.cache_clear()
    try:
        get_retriever.cache_clear()
    except Exception:
        pass


@pytest.fixture()
def sample_space() -> ParkingSpace:
    return ParkingSpace(
        space_id="A-01",
        zone="A",
        space_type=SpaceType.STANDARD,
        status=SpaceStatus.AVAILABLE,
        price_per_hour=3.0,
        floor=1,
    )


# ---------------------------------------------------------------------------
# _parse_utc helper
# ---------------------------------------------------------------------------


def test_parse_utc_valid():
    dt = _parse_utc("2026-06-01T10:00:00+00:00")
    assert dt.tzinfo is not None
    assert dt.tzinfo == timezone.utc


def test_parse_utc_naive_raises():
    with pytest.raises(ValueError, match="timezone-aware"):
        _parse_utc("2026-06-01T10:00:00")


def test_parse_utc_non_utc_converted():
    dt = _parse_utc("2026-06-01T12:00:00+02:00")
    assert dt.hour == 10  # converted to UTC
    assert dt.tzinfo == timezone.utc


# ---------------------------------------------------------------------------
# search_parking_info
# ---------------------------------------------------------------------------


def test_search_parking_info_returns_context():
    mock_retriever = MagicMock()
    mock_retriever.retrieve_context.return_value = "Parking opens at 06:00."

    with patch("parking_chatbot.agent.tools.get_retriever", return_value=mock_retriever):
        result = search_parking_info.invoke({"query": "opening hours"})

    assert "06:00" in result
    mock_retriever.retrieve_context.assert_called_once_with("opening hours")


def test_search_parking_info_empty_context():
    mock_retriever = MagicMock()
    mock_retriever.retrieve_context.return_value = ""

    with patch("parking_chatbot.agent.tools.get_retriever", return_value=mock_retriever):
        result = search_parking_info.invoke({"query": "something obscure"})

    assert "No relevant information" in result


def test_search_parking_info_pii_redacted():
    """PII in retrieved content must be redacted before returning."""
    mock_retriever = MagicMock()
    mock_retriever.retrieve_context.return_value = "Contact admin@parking.com for info."

    with patch("parking_chatbot.agent.tools.get_retriever", return_value=mock_retriever):
        result = search_parking_info.invoke({"query": "contact"})

    assert "admin@parking.com" not in result
    assert "[EMAIL]" in result


def test_search_parking_info_handles_exception():
    with patch(
        "parking_chatbot.agent.tools.get_retriever",
        side_effect=RuntimeError("chroma offline"),
    ):
        result = search_parking_info.invoke({"query": "test"})

    assert "failed" in result.lower()


# ---------------------------------------------------------------------------
# check_availability
# ---------------------------------------------------------------------------


def test_check_availability_returns_json(sample_space):
    mock_db_instance = AsyncMock()
    mock_db_instance.__aenter__ = AsyncMock(return_value=mock_db_instance)
    mock_db_instance.__aexit__ = AsyncMock(return_value=False)
    mock_db_instance.get_available_spaces = AsyncMock(return_value=[sample_space])

    with patch("parking_chatbot.agent.tools.ParkingDB", return_value=mock_db_instance):
        result = check_availability.invoke(
            {
                "start_time": "2026-06-01T10:00:00+00:00",
                "end_time": "2026-06-01T12:00:00+00:00",
            }
        )

    data = json.loads(result)
    assert len(data) == 1
    assert data[0]["space_id"] == "A-01"


def test_check_availability_no_spaces(sample_space):
    mock_db_instance = AsyncMock()
    mock_db_instance.__aenter__ = AsyncMock(return_value=mock_db_instance)
    mock_db_instance.__aexit__ = AsyncMock(return_value=False)
    mock_db_instance.get_available_spaces = AsyncMock(return_value=[])

    with patch("parking_chatbot.agent.tools.ParkingDB", return_value=mock_db_instance):
        result = check_availability.invoke(
            {
                "start_time": "2026-06-01T10:00:00+00:00",
                "end_time": "2026-06-01T12:00:00+00:00",
            }
        )

    assert "No spaces available" in result


def test_check_availability_end_before_start():
    result = check_availability.invoke(
        {
            "start_time": "2026-06-01T12:00:00+00:00",
            "end_time": "2026-06-01T10:00:00+00:00",
        }
    )
    assert "end_time must be after start_time" in result


def test_check_availability_invalid_space_type():
    result = check_availability.invoke(
        {
            "start_time": "2026-06-01T10:00:00+00:00",
            "end_time": "2026-06-01T12:00:00+00:00",
            "space_type": "HELICOPTER",
        }
    )
    assert "Unknown space_type" in result


def test_check_availability_with_space_type_filter(sample_space):
    mock_db_instance = AsyncMock()
    mock_db_instance.__aenter__ = AsyncMock(return_value=mock_db_instance)
    mock_db_instance.__aexit__ = AsyncMock(return_value=False)
    mock_db_instance.get_available_spaces = AsyncMock(return_value=[sample_space])

    with patch("parking_chatbot.agent.tools.ParkingDB", return_value=mock_db_instance):
        result = check_availability.invoke(
            {
                "start_time": "2026-06-01T10:00:00+00:00",
                "end_time": "2026-06-01T12:00:00+00:00",
                "space_type": "STANDARD",
            }
        )

    data = json.loads(result)
    assert data[0]["space_type"] == "STANDARD"


# ---------------------------------------------------------------------------
# save_reservation_details
# ---------------------------------------------------------------------------


def test_save_reservation_details_success():
    mock_db_instance = AsyncMock()
    mock_db_instance.__aenter__ = AsyncMock(return_value=mock_db_instance)
    mock_db_instance.__aexit__ = AsyncMock(return_value=False)
    mock_db_instance.init_schema = AsyncMock()
    mock_db_instance.create_reservation = AsyncMock()

    with patch("parking_chatbot.agent.tools.ParkingDB", return_value=mock_db_instance):
        result = save_reservation_details.invoke(
            {
                "name": "Alice",
                "surname": "Smith",
                "car_number": "AB12 CDE",
                "space_id": "A-01",
                "start_time": "2026-06-01T10:00:00+00:00",
                "end_time": "2026-06-01T12:00:00+00:00",
            }
        )

    assert "confirmed" in result.lower()
    assert "A-01" in result
    mock_db_instance.create_reservation.assert_called_once()


def test_save_reservation_details_invalid_car_number():
    result = save_reservation_details.invoke(
        {
            "name": "Alice",
            "surname": "Smith",
            "car_number": "!!!",
            "space_id": "A-01",
            "start_time": "2026-06-01T10:00:00+00:00",
            "end_time": "2026-06-01T12:00:00+00:00",
        }
    )
    assert "failed" in result.lower() or "Reservation failed" in result


def test_save_reservation_end_before_start():
    result = save_reservation_details.invoke(
        {
            "name": "Alice",
            "surname": "Smith",
            "car_number": "AB12CDE",
            "space_id": "A-01",
            "start_time": "2026-06-01T12:00:00+00:00",
            "end_time": "2026-06-01T10:00:00+00:00",
        }
    )
    assert "end_time must be after start_time" in result
