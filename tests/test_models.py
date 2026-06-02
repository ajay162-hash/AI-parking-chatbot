"""Tests for src/parking_chatbot/models.py

Coverage
--------
- All enum members present and serialize as their string values
- ParkingSpace: construction, auto-IDs, defaults, price/zone/notes validation
- UserDetails: construction, car-plate normalisation and format enforcement,
  name/surname stripping and blank rejection
- Reservation: construction, auto-IDs, defaults, end > start constraint,
  naive datetime rejection
- ReservationRequest: agent-selection mode, end > start constraint
- ReservationResult: success and failure variants
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from parking_chatbot.models import (
    ParkingSpace,
    Reservation,
    ReservationRequest,
    ReservationResult,
    ReservationStatus,
    SpaceStatus,
    SpaceType,
    UserDetails,
)

# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────

_NOW = datetime.now(tz=timezone.utc)
_IN_1H = _NOW + timedelta(hours=1)
_IN_2H = _NOW + timedelta(hours=2)


def _user(**kwargs) -> UserDetails:
    defaults = dict(name="John", surname="Doe", car_number="AB 1234")
    defaults.update(kwargs)
    return UserDetails(**defaults)


def _space(**kwargs) -> ParkingSpace:
    defaults = dict(zone="A", price_per_hour=5.0)
    defaults.update(kwargs)
    return ParkingSpace(**defaults)


def _reservation(**kwargs) -> Reservation:
    defaults = dict(
        user_details=_user(),
        space_id="A-01",
        start_time=_NOW,
        end_time=_IN_1H,
    )
    defaults.update(kwargs)
    return Reservation(**defaults)


def _request(**kwargs) -> ReservationRequest:
    defaults = dict(
        user_details=_user(),
        start_time=_NOW,
        end_time=_IN_1H,
    )
    defaults.update(kwargs)
    return ReservationRequest(**defaults)


# ─────────────────────────────────────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────────────────────────────────────


class TestEnums:
    def test_space_type_members(self):
        assert {m.value for m in SpaceType} == {
            "STANDARD", "COMPACT", "DISABLED", "EV_CHARGING"
        }

    def test_space_status_members(self):
        assert {m.value for m in SpaceStatus} == {
            "AVAILABLE", "OCCUPIED", "RESERVED", "MAINTENANCE"
        }

    def test_reservation_status_members(self):
        assert {m.value for m in ReservationStatus} == {
            "PENDING", "APPROVED", "REFUSED", "COMPLETED"
        }

    def test_enums_are_str_subclass(self):
        assert isinstance(SpaceType.STANDARD, str)
        assert isinstance(SpaceStatus.AVAILABLE, str)
        assert isinstance(ReservationStatus.PENDING, str)

    def test_enums_equal_their_string_value(self):
        """str(Enum) members must compare equal to their value string."""
        assert SpaceType.EV_CHARGING == "EV_CHARGING"
        assert SpaceStatus.MAINTENANCE == "MAINTENANCE"
        assert ReservationStatus.COMPLETED == "COMPLETED"


# ─────────────────────────────────────────────────────────────────────────────
# ParkingSpace
# ─────────────────────────────────────────────────────────────────────────────


class TestParkingSpace:
    def test_minimal_valid_construction(self):
        space = _space()
        assert space.zone == "A"
        assert space.price_per_hour == 5.0

    def test_default_space_type_is_standard(self):
        assert _space().space_type == SpaceType.STANDARD

    def test_default_status_is_available(self):
        assert _space().status == SpaceStatus.AVAILABLE

    def test_space_id_auto_generated_and_unique(self):
        """Two independent instances must receive different auto-IDs."""
        assert _space().space_id != _space().space_id

    def test_zero_price_is_valid(self):
        assert _space(price_per_hour=0.0).price_per_hour == 0.0

    def test_negative_price_raises(self):
        with pytest.raises(ValidationError):
            _space(price_per_hour=-0.01)

    def test_blank_zone_raises(self):
        with pytest.raises(ValidationError):
            _space(zone="   ")

    def test_whitespace_zone_stripped(self):
        assert _space(zone="  B  ").zone == "B"

    def test_floor_and_notes_default_to_none(self):
        space = _space()
        assert space.floor is None
        assert space.notes is None

    def test_negative_floor_accepted(self):
        """Underground levels use negative integers."""
        assert _space(floor=-1).floor == -1

    def test_notes_at_max_length_accepted(self):
        _space(notes="x" * 500)  # must not raise

    def test_notes_exceeding_max_length_raises(self):
        with pytest.raises(ValidationError):
            _space(notes="x" * 501)

    def test_ev_charging_type_accepted(self):
        assert _space(space_type=SpaceType.EV_CHARGING).space_type == SpaceType.EV_CHARGING

    def test_maintenance_status_accepted(self):
        assert _space(status=SpaceStatus.MAINTENANCE).status == SpaceStatus.MAINTENANCE


# ─────────────────────────────────────────────────────────────────────────────
# UserDetails
# ─────────────────────────────────────────────────────────────────────────────


class TestUserDetails:
    def test_valid_construction(self):
        u = _user()
        assert u.name == "John"
        assert u.surname == "Doe"
        assert u.car_number == "AB 1234"

    def test_car_number_normalised_to_uppercase(self):
        assert _user(car_number="ab 1234").car_number == "AB 1234"

    def test_car_number_with_hyphen_is_valid(self):
        assert _user(car_number="ABC-123").car_number == "ABC-123"

    def test_car_number_all_alphanumeric_is_valid(self):
        assert _user(car_number="XY12345").car_number == "XY12345"

    def test_car_number_minimum_length_three(self):
        """Three-character plate is the shortest valid format."""
        assert _user(car_number="A1B").car_number == "A1B"

    def test_car_number_two_chars_raises(self):
        """Two characters is below the 3-char minimum."""
        with pytest.raises(ValidationError):
            _user(car_number="AB")

    def test_car_number_eleven_chars_raises(self):
        """Eleven characters exceeds the 10-char maximum."""
        with pytest.raises(ValidationError):
            _user(car_number="AB123456789")

    def test_car_number_with_special_char_raises(self):
        with pytest.raises(ValidationError):
            _user(car_number="AB@1234")

    def test_car_number_starting_with_hyphen_raises(self):
        with pytest.raises(ValidationError):
            _user(car_number="-AB1234")

    def test_car_number_ending_with_hyphen_raises(self):
        with pytest.raises(ValidationError):
            _user(car_number="AB1234-")

    def test_blank_name_raises(self):
        with pytest.raises(ValidationError):
            _user(name="   ")

    def test_empty_surname_raises(self):
        with pytest.raises(ValidationError):
            _user(surname="")

    def test_name_whitespace_stripped(self):
        assert _user(name="  Alice  ").name == "Alice"

    def test_surname_whitespace_stripped(self):
        assert _user(surname="  Smith  ").surname == "Smith"


# ─────────────────────────────────────────────────────────────────────────────
# Reservation
# ─────────────────────────────────────────────────────────────────────────────


class TestReservation:
    def test_valid_construction(self):
        r = _reservation()
        assert r.space_id == "A-01"
        assert r.user_details.name == "John"

    def test_default_status_is_pending(self):
        assert _reservation().status == ReservationStatus.PENDING

    def test_reservation_id_auto_generated_and_unique(self):
        assert _reservation().reservation_id != _reservation().reservation_id

    def test_created_at_is_timezone_aware(self):
        r = _reservation()
        assert r.created_at.tzinfo is not None

    def test_end_equal_to_start_raises(self):
        with pytest.raises(ValidationError):
            _reservation(start_time=_NOW, end_time=_NOW)

    def test_end_before_start_raises(self):
        with pytest.raises(ValidationError):
            _reservation(start_time=_IN_1H, end_time=_NOW)

    def test_multi_hour_range_valid(self):
        r = _reservation(start_time=_NOW, end_time=_IN_2H)
        assert r.end_time == _IN_2H

    def test_explicit_status_accepted(self):
        r = _reservation(status=ReservationStatus.APPROVED)
        assert r.status == ReservationStatus.APPROVED

    def test_naive_start_datetime_raises(self):
        """AwareDatetime must reject naive (tz-unaware) datetimes."""
        naive = datetime(2026, 6, 1, 10, 0, 0)
        with pytest.raises(ValidationError):
            _reservation(start_time=naive, end_time=_IN_1H)

    def test_naive_end_datetime_raises(self):
        naive = datetime(2026, 6, 1, 12, 0, 0)
        with pytest.raises(ValidationError):
            _reservation(start_time=_NOW, end_time=naive)

    def test_model_dump_is_serialisable(self):
        """model_dump() must produce a plain dict (no custom types)."""
        data = _reservation().model_dump()
        assert isinstance(data, dict)
        assert "reservation_id" in data
        assert "user_details" in data


# ─────────────────────────────────────────────────────────────────────────────
# ReservationRequest
# ─────────────────────────────────────────────────────────────────────────────


class TestReservationRequest:
    def test_valid_with_explicit_space_id(self):
        req = _request(space_id="B-05")
        assert req.space_id == "B-05"

    def test_valid_without_space_id_agent_selects(self):
        """space_id=None + type preference = agent-selection mode."""
        req = _request(space_type_preference=SpaceType.EV_CHARGING)
        assert req.space_id is None
        assert req.space_type_preference == SpaceType.EV_CHARGING

    def test_all_optional_fields_default_to_none(self):
        req = _request()
        assert req.space_id is None
        assert req.space_type_preference is None

    def test_end_equal_to_start_raises(self):
        with pytest.raises(ValidationError):
            _request(start_time=_NOW, end_time=_NOW)

    def test_end_before_start_raises(self):
        with pytest.raises(ValidationError):
            _request(start_time=_IN_1H, end_time=_NOW)

    def test_disabled_preference_accepted(self):
        req = _request(space_type_preference=SpaceType.DISABLED)
        assert req.space_type_preference == SpaceType.DISABLED


# ─────────────────────────────────────────────────────────────────────────────
# ReservationResult
# ─────────────────────────────────────────────────────────────────────────────


class TestReservationResult:
    def test_success_result_with_reservation(self):
        result = ReservationResult(
            success=True,
            reservation=_reservation(),
            message="Space A-01 has been reserved.",
        )
        assert result.success is True
        assert result.reservation is not None
        assert result.error_code is None

    def test_failure_result_without_reservation(self):
        result = ReservationResult(
            success=False,
            message="No spaces available for the requested time.",
            error_code="SPACE_UNAVAILABLE",
        )
        assert result.success is False
        assert result.reservation is None
        assert result.error_code == "SPACE_UNAVAILABLE"

    def test_error_code_defaults_to_none(self):
        result = ReservationResult(success=True, message="OK")
        assert result.error_code is None

    def test_reservation_defaults_to_none(self):
        result = ReservationResult(success=False, message="Error")
        assert result.reservation is None

    def test_result_message_preserved(self):
        msg = "Booking confirmed for 10:00–11:00."
        result = ReservationResult(success=True, message=msg)
        assert result.message == msg
