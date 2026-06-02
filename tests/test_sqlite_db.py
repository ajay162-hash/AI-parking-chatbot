"""Tests for src/parking_chatbot/db/sqlite_db.py

Uses a temporary file-backed SQLite DB (via pytest's ``tmp_path``) so every
test runs against a clean, isolated database and never touches real data.

Coverage
--------
- Schema: file creation, idempotent re-init
- ParkingSpace CRUD: add, get, list (with/without filter), status update
- Reservation CRUD: create, get, list (filtered), status update
- Availability: no constraints, time-window overlap, type filter
- Double-booking: PENDING and APPROVED reservations block a space
- Edge cases: missing rows return None/False, REFUSED reservations don't
  block, adjacent windows don't overlap, FK violation on unknown space
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from parking_chatbot.db.sqlite_db import ParkingDB
from parking_chatbot.models import (
    ParkingSpace,
    Reservation,
    ReservationStatus,
    SpaceStatus,
    SpaceType,
    UserDetails,
)

# ─── Module-level time anchors ────────────────────────────────────────────────

_NOW = datetime.now(tz=timezone.utc)
_IN_1H = _NOW + timedelta(hours=1)
_IN_2H = _NOW + timedelta(hours=2)
_IN_3H = _NOW + timedelta(hours=3)

# ─── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture()
async def db(tmp_path: Path) -> ParkingDB:
    """Return an initialised :class:`ParkingDB` backed by a temp file."""
    parking_db = ParkingDB(db_path=tmp_path / "test_parking.db")
    await parking_db.init_schema()
    return parking_db


# ─── Factory helpers ──────────────────────────────────────────────────────────


def _make_space(
    zone: str = "A",
    price: float = 5.0,
    space_type: SpaceType = SpaceType.STANDARD,
    status: SpaceStatus = SpaceStatus.AVAILABLE,
) -> ParkingSpace:
    return ParkingSpace(
        space_id=str(uuid.uuid4()),
        zone=zone,
        price_per_hour=price,
        space_type=space_type,
        status=status,
    )


def _make_reservation(
    space_id: str,
    start: datetime,
    end: datetime,
    status: ReservationStatus = ReservationStatus.PENDING,
) -> Reservation:
    return Reservation(
        user_details=UserDetails(name="Jane", surname="Doe", car_number="AB 1234"),
        space_id=space_id,
        start_time=start,
        end_time=end,
        status=status,
    )


# ─── Schema ───────────────────────────────────────────────────────────────────


class TestSchema:
    async def test_init_creates_db_file(self, tmp_path: Path) -> None:
        db_path = tmp_path / "nested" / "sub" / "parking.db"
        parking_db = ParkingDB(db_path=db_path)
        await parking_db.init_schema()
        assert db_path.exists()

    async def test_init_is_idempotent(self, db: ParkingDB) -> None:
        """Calling init_schema a second time must not raise or corrupt data."""
        space = _make_space()
        await db.add_parking_space(space)
        await db.init_schema()  # second call
        retrieved = await db.get_parking_space(space.space_id)
        assert retrieved is not None  # existing data preserved


# ─── Parking space CRUD ───────────────────────────────────────────────────────


class TestParkingSpaceCRUD:
    async def test_add_and_get_space(self, db: ParkingDB) -> None:
        space = _make_space(zone="B", price=8.0)
        await db.add_parking_space(space)
        retrieved = await db.get_parking_space(space.space_id)
        assert retrieved is not None
        assert retrieved.space_id == space.space_id
        assert retrieved.zone == "B"
        assert retrieved.price_per_hour == 8.0

    async def test_get_nonexistent_returns_none(self, db: ParkingDB) -> None:
        assert await db.get_parking_space("no-such-id") is None

    async def test_list_returns_all_spaces(self, db: ParkingDB) -> None:
        s1, s2, s3 = _make_space("A"), _make_space("B"), _make_space("C")
        for s in (s1, s2, s3):
            await db.add_parking_space(s)
        spaces = await db.list_parking_spaces()
        assert len(spaces) == 3

    async def test_list_empty_db_returns_empty_list(self, db: ParkingDB) -> None:
        assert await db.list_parking_spaces() == []

    async def test_list_filter_by_status(self, db: ParkingDB) -> None:
        available = _make_space(status=SpaceStatus.AVAILABLE)
        maint = _make_space(status=SpaceStatus.MAINTENANCE)
        await db.add_parking_space(available)
        await db.add_parking_space(maint)
        result = await db.list_parking_spaces(status=SpaceStatus.AVAILABLE)
        assert len(result) == 1
        assert result[0].space_id == available.space_id

    async def test_update_space_status_returns_true(self, db: ParkingDB) -> None:
        space = _make_space()
        await db.add_parking_space(space)
        ok = await db.update_space_status(space.space_id, SpaceStatus.MAINTENANCE)
        assert ok is True
        updated = await db.get_parking_space(space.space_id)
        assert updated.status == SpaceStatus.MAINTENANCE

    async def test_update_nonexistent_space_returns_false(self, db: ParkingDB) -> None:
        assert await db.update_space_status("ghost", SpaceStatus.OCCUPIED) is False

    async def test_floor_and_notes_persisted(self, db: ParkingDB) -> None:
        space = ParkingSpace(
            space_id=str(uuid.uuid4()),
            zone="C",
            price_per_hour=12.5,
            floor=-2,
            notes="Deep underground",
        )
        await db.add_parking_space(space)
        retrieved = await db.get_parking_space(space.space_id)
        assert retrieved.floor == -2
        assert retrieved.notes == "Deep underground"

    async def test_space_type_persisted(self, db: ParkingDB) -> None:
        space = _make_space(space_type=SpaceType.EV_CHARGING)
        await db.add_parking_space(space)
        retrieved = await db.get_parking_space(space.space_id)
        assert retrieved.space_type == SpaceType.EV_CHARGING


# ─── Reservation CRUD ─────────────────────────────────────────────────────────


class TestReservationCRUD:
    async def test_create_and_get_reservation(self, db: ParkingDB) -> None:
        space = _make_space()
        await db.add_parking_space(space)
        res = _make_reservation(space.space_id, _NOW, _IN_1H)
        await db.create_reservation(res)
        retrieved = await db.get_reservation(res.reservation_id)
        assert retrieved is not None
        assert retrieved.reservation_id == res.reservation_id
        assert retrieved.space_id == space.space_id

    async def test_get_nonexistent_reservation_returns_none(self, db: ParkingDB) -> None:
        assert await db.get_reservation("no-such-id") is None

    async def test_user_details_round_trip(self, db: ParkingDB) -> None:
        space = _make_space()
        await db.add_parking_space(space)
        res = _make_reservation(space.space_id, _NOW, _IN_1H)
        await db.create_reservation(res)
        retrieved = await db.get_reservation(res.reservation_id)
        assert retrieved.user_details.name == "Jane"
        assert retrieved.user_details.surname == "Doe"
        assert retrieved.user_details.car_number == "AB 1234"

    async def test_datetimes_round_trip_timezone_aware(self, db: ParkingDB) -> None:
        """start_time and end_time must come back as timezone-aware datetimes."""
        space = _make_space()
        await db.add_parking_space(space)
        res = _make_reservation(space.space_id, _NOW, _IN_2H)
        await db.create_reservation(res)
        retrieved = await db.get_reservation(res.reservation_id)
        assert retrieved.start_time.tzinfo is not None
        assert retrieved.end_time.tzinfo is not None

    async def test_update_reservation_to_approved(self, db: ParkingDB) -> None:
        space = _make_space()
        await db.add_parking_space(space)
        res = _make_reservation(space.space_id, _NOW, _IN_1H)
        await db.create_reservation(res)
        ok = await db.update_reservation_status(
            res.reservation_id, ReservationStatus.APPROVED
        )
        assert ok is True
        updated = await db.get_reservation(res.reservation_id)
        assert updated.status == ReservationStatus.APPROVED

    async def test_update_reservation_to_refused(self, db: ParkingDB) -> None:
        space = _make_space()
        await db.add_parking_space(space)
        res = _make_reservation(space.space_id, _NOW, _IN_1H)
        await db.create_reservation(res)
        await db.update_reservation_status(res.reservation_id, ReservationStatus.REFUSED)
        updated = await db.get_reservation(res.reservation_id)
        assert updated.status == ReservationStatus.REFUSED

    async def test_update_nonexistent_reservation_returns_false(
        self, db: ParkingDB
    ) -> None:
        ok = await db.update_reservation_status("ghost", ReservationStatus.APPROVED)
        assert ok is False

    async def test_list_reservations_by_space(self, db: ParkingDB) -> None:
        space = _make_space()
        await db.add_parking_space(space)
        r1 = _make_reservation(space.space_id, _NOW, _IN_1H)
        r2 = _make_reservation(space.space_id, _IN_2H, _IN_3H)
        await db.create_reservation(r1)
        await db.create_reservation(r2)
        results = await db.list_reservations(space_id=space.space_id)
        assert len(results) == 2

    async def test_list_reservations_by_status(self, db: ParkingDB) -> None:
        space = _make_space()
        await db.add_parking_space(space)
        pending = _make_reservation(space.space_id, _NOW, _IN_1H)
        approved = _make_reservation(
            space.space_id, _IN_2H, _IN_3H, ReservationStatus.APPROVED
        )
        await db.create_reservation(pending)
        await db.create_reservation(approved)
        results = await db.list_reservations(status=ReservationStatus.APPROVED)
        assert len(results) == 1
        assert results[0].reservation_id == approved.reservation_id

    async def test_fk_violation_on_unknown_space(self, db: ParkingDB) -> None:
        """Creating a reservation for a non-existent space must raise."""
        import aiosqlite

        res = _make_reservation("nonexistent-space-id", _NOW, _IN_1H)
        with pytest.raises(aiosqlite.IntegrityError):
            await db.create_reservation(res)


# ─── Availability ─────────────────────────────────────────────────────────────


class TestAvailability:
    async def test_available_space_returned_no_filter(self, db: ParkingDB) -> None:
        space = _make_space()
        await db.add_parking_space(space)
        results = await db.get_available_spaces()
        assert any(s.space_id == space.space_id for s in results)

    async def test_empty_db_returns_empty_list(self, db: ParkingDB) -> None:
        assert await db.get_available_spaces() == []

    async def test_maintenance_space_always_excluded(self, db: ParkingDB) -> None:
        space = _make_space(status=SpaceStatus.MAINTENANCE)
        await db.add_parking_space(space)
        results = await db.get_available_spaces()
        assert not any(s.space_id == space.space_id for s in results)

    async def test_pending_reservation_blocks_overlapping_window(
        self, db: ParkingDB
    ) -> None:
        """A PENDING reservation must hide the space from the overlapping query."""
        space = _make_space()
        await db.add_parking_space(space)
        await db.create_reservation(_make_reservation(space.space_id, _NOW, _IN_2H))
        results = await db.get_available_spaces(start_time=_NOW, end_time=_IN_1H)
        assert not any(s.space_id == space.space_id for s in results)

    async def test_double_booking_approved_blocks_space(self, db: ParkingDB) -> None:
        """An APPROVED reservation must prevent a second booking for same window."""
        space = _make_space()
        await db.add_parking_space(space)
        res = _make_reservation(
            space.space_id, _NOW, _IN_2H, ReservationStatus.APPROVED
        )
        await db.create_reservation(res)
        results = await db.get_available_spaces(start_time=_NOW, end_time=_IN_2H)
        assert not any(s.space_id == space.space_id for s in results)

    async def test_refused_reservation_does_not_block_space(
        self, db: ParkingDB
    ) -> None:
        """A REFUSED reservation must NOT affect availability."""
        space = _make_space()
        await db.add_parking_space(space)
        res = _make_reservation(
            space.space_id, _NOW, _IN_2H, ReservationStatus.REFUSED
        )
        await db.create_reservation(res)
        results = await db.get_available_spaces(start_time=_NOW, end_time=_IN_2H)
        assert any(s.space_id == space.space_id for s in results)

    async def test_completed_reservation_does_not_block_space(
        self, db: ParkingDB
    ) -> None:
        """A COMPLETED reservation must NOT affect availability."""
        space = _make_space()
        await db.add_parking_space(space)
        res = _make_reservation(
            space.space_id, _NOW, _IN_2H, ReservationStatus.COMPLETED
        )
        await db.create_reservation(res)
        results = await db.get_available_spaces(start_time=_NOW, end_time=_IN_2H)
        assert any(s.space_id == space.space_id for s in results)

    async def test_adjacent_window_not_blocked(self, db: ParkingDB) -> None:
        """Reservation [NOW, IN_1H] must NOT block the adjacent window [IN_1H, IN_2H]."""
        space = _make_space()
        await db.add_parking_space(space)
        await db.create_reservation(_make_reservation(space.space_id, _NOW, _IN_1H))
        results = await db.get_available_spaces(start_time=_IN_1H, end_time=_IN_2H)
        assert any(s.space_id == space.space_id for s in results)

    async def test_filter_by_space_type(self, db: ParkingDB) -> None:
        standard = _make_space(space_type=SpaceType.STANDARD)
        ev = _make_space(space_type=SpaceType.EV_CHARGING)
        await db.add_parking_space(standard)
        await db.add_parking_space(ev)
        results = await db.get_available_spaces(space_type=SpaceType.EV_CHARGING)
        ids = {s.space_id for s in results}
        assert ev.space_id in ids
        assert standard.space_id not in ids

    async def test_filter_by_type_and_time_combined(self, db: ParkingDB) -> None:
        """Type filter and time-window filter must work together correctly."""
        ev_free = _make_space(space_type=SpaceType.EV_CHARGING)
        ev_busy = _make_space(space_type=SpaceType.EV_CHARGING)
        await db.add_parking_space(ev_free)
        await db.add_parking_space(ev_busy)
        # Block ev_busy for the query window
        await db.create_reservation(
            _make_reservation(ev_busy.space_id, _NOW, _IN_2H)
        )
        results = await db.get_available_spaces(
            start_time=_NOW,
            end_time=_IN_1H,
            space_type=SpaceType.EV_CHARGING,
        )
        ids = {s.space_id for s in results}
        assert ev_free.space_id in ids
        assert ev_busy.space_id not in ids

    async def test_multiple_spaces_only_free_ones_returned(
        self, db: ParkingDB
    ) -> None:
        """With a mix of free and reserved spaces, only free ones appear."""
        free1 = _make_space(zone="A")
        free2 = _make_space(zone="B")
        booked = _make_space(zone="C")
        for s in (free1, free2, booked):
            await db.add_parking_space(s)
        await db.create_reservation(
            _make_reservation(booked.space_id, _NOW, _IN_2H)
        )
        results = await db.get_available_spaces(start_time=_NOW, end_time=_IN_1H)
        ids = {s.space_id for s in results}
        assert free1.space_id in ids
        assert free2.space_id in ids
        assert booked.space_id not in ids
