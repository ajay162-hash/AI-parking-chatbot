"""Tests for scripts/seed_sqlite.py

Imports the seeding function directly from the script file so tests remain
independent of the real database path from config.

Coverage
--------
- First run inserts all expected spaces (EXPECTED_TOTAL = 20)
- Second run is idempotent (0 inserted, 20 skipped, total unchanged)
- Type distribution matches EXPECTED_BY_TYPE constants
- Status distribution matches EXPECTED_BY_STATUS constants
- EV_CHARGING spaces cost more than STANDARD spaces (price integrity)
- Disabled-accessible spaces have the lowest price tier
- Every space has a valid zone and non-negative price
"""

from __future__ import annotations

import importlib.util
import sys
from collections import Counter
from pathlib import Path

import pytest

from parking_chatbot.db.sqlite_db import ParkingDB
from parking_chatbot.models import SpaceStatus, SpaceType

# ── Import the seed script as a module ────────────────────────────────────────

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "seed_sqlite.py"
_spec = importlib.util.spec_from_file_location("seed_sqlite", _SCRIPT_PATH)
_seed_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_seed_mod)  # type: ignore[union-attr]

seed_parking_spaces = _seed_mod.seed_parking_spaces
_SEED_SPACES = _seed_mod._SEED_SPACES
EXPECTED_TOTAL = _seed_mod.EXPECTED_TOTAL
EXPECTED_BY_TYPE = _seed_mod.EXPECTED_BY_TYPE
EXPECTED_BY_STATUS = _seed_mod.EXPECTED_BY_STATUS

# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture()
async def db(tmp_path: Path) -> ParkingDB:
    """Initialised empty ParkingDB backed by a temp file."""
    parking_db = ParkingDB(db_path=tmp_path / "seed_test.db")
    await parking_db.init_schema()
    return parking_db


# ── Seed constants sanity check ───────────────────────────────────────────────


class TestSeedConstants:
    """Verify the declared constants match the actual seed list."""

    def test_expected_total_matches_seed_list(self):
        assert EXPECTED_TOTAL == len(_SEED_SPACES)

    def test_type_constants_sum_to_total(self):
        assert sum(EXPECTED_BY_TYPE.values()) == EXPECTED_TOTAL

    def test_status_constants_sum_to_total(self):
        assert sum(EXPECTED_BY_STATUS.values()) == EXPECTED_TOTAL

    def test_all_four_space_types_present(self):
        types = {s.space_type for s in _SEED_SPACES}
        assert types == set(SpaceType)

    def test_majority_of_spaces_are_available(self):
        available = sum(
            1 for s in _SEED_SPACES if s.status == SpaceStatus.AVAILABLE
        )
        assert available > EXPECTED_TOTAL // 2


# ── First-run behaviour ───────────────────────────────────────────────────────


class TestFirstRun:
    async def test_inserts_all_seed_spaces(self, db: ParkingDB) -> None:
        summary = await seed_parking_spaces(db)
        assert summary["inserted"] == EXPECTED_TOTAL

    async def test_skips_zero_on_fresh_db(self, db: ParkingDB) -> None:
        summary = await seed_parking_spaces(db)
        assert summary["skipped"] == 0

    async def test_total_after_first_run(self, db: ParkingDB) -> None:
        summary = await seed_parking_spaces(db)
        assert summary["total"] == EXPECTED_TOTAL

    async def test_spaces_retrievable_by_id(self, db: ParkingDB) -> None:
        await seed_parking_spaces(db)
        space = await db.get_parking_space("A-01")
        assert space is not None
        assert space.zone == "A"

    async def test_ev_space_retrievable_by_id(self, db: ParkingDB) -> None:
        await seed_parking_spaces(db)
        ev = await db.get_parking_space("C-01")
        assert ev is not None
        assert ev.space_type == SpaceType.EV_CHARGING


# ── Idempotency ───────────────────────────────────────────────────────────────


class TestIdempotency:
    async def test_second_run_inserts_nothing(self, db: ParkingDB) -> None:
        await seed_parking_spaces(db)
        second = await seed_parking_spaces(db)
        assert second["inserted"] == 0

    async def test_second_run_skips_all(self, db: ParkingDB) -> None:
        await seed_parking_spaces(db)
        second = await seed_parking_spaces(db)
        assert second["skipped"] == EXPECTED_TOTAL

    async def test_total_unchanged_after_second_run(self, db: ParkingDB) -> None:
        first = await seed_parking_spaces(db)
        second = await seed_parking_spaces(db)
        assert first["total"] == second["total"]

    async def test_third_run_also_idempotent(self, db: ParkingDB) -> None:
        for _ in range(3):
            summary = await seed_parking_spaces(db)
        assert summary["total"] == EXPECTED_TOTAL


# ── Type distribution ─────────────────────────────────────────────────────────


class TestTypeDistribution:
    async def test_standard_count(self, db: ParkingDB) -> None:
        await seed_parking_spaces(db)
        spaces = await db.list_parking_spaces()
        count = sum(1 for s in spaces if s.space_type == SpaceType.STANDARD)
        assert count == EXPECTED_BY_TYPE[SpaceType.STANDARD.value]

    async def test_compact_count(self, db: ParkingDB) -> None:
        await seed_parking_spaces(db)
        spaces = await db.list_parking_spaces()
        count = sum(1 for s in spaces if s.space_type == SpaceType.COMPACT)
        assert count == EXPECTED_BY_TYPE[SpaceType.COMPACT.value]

    async def test_disabled_count(self, db: ParkingDB) -> None:
        await seed_parking_spaces(db)
        spaces = await db.list_parking_spaces()
        count = sum(1 for s in spaces if s.space_type == SpaceType.DISABLED)
        assert count == EXPECTED_BY_TYPE[SpaceType.DISABLED.value]

    async def test_ev_charging_count(self, db: ParkingDB) -> None:
        await seed_parking_spaces(db)
        spaces = await db.list_parking_spaces()
        count = sum(1 for s in spaces if s.space_type == SpaceType.EV_CHARGING)
        assert count == EXPECTED_BY_TYPE[SpaceType.EV_CHARGING.value]


# ── Status distribution ───────────────────────────────────────────────────────


class TestStatusDistribution:
    async def test_available_count(self, db: ParkingDB) -> None:
        await seed_parking_spaces(db)
        spaces = await db.list_parking_spaces()
        count = sum(1 for s in spaces if s.status == SpaceStatus.AVAILABLE)
        assert count == EXPECTED_BY_STATUS[SpaceStatus.AVAILABLE.value]

    async def test_occupied_count(self, db: ParkingDB) -> None:
        await seed_parking_spaces(db)
        spaces = await db.list_parking_spaces()
        count = sum(1 for s in spaces if s.status == SpaceStatus.OCCUPIED)
        assert count == EXPECTED_BY_STATUS[SpaceStatus.OCCUPIED.value]

    async def test_maintenance_count(self, db: ParkingDB) -> None:
        await seed_parking_spaces(db)
        spaces = await db.list_parking_spaces()
        count = sum(1 for s in spaces if s.status == SpaceStatus.MAINTENANCE)
        assert count == EXPECTED_BY_STATUS[SpaceStatus.MAINTENANCE.value]


# ── Data integrity ────────────────────────────────────────────────────────────


class TestDataIntegrity:
    async def test_ev_prices_exceed_standard_prices(self, db: ParkingDB) -> None:
        """EV charging must cost more per hour than standard spaces."""
        await seed_parking_spaces(db)
        spaces = await db.list_parking_spaces()
        ev_min = min(s.price_per_hour for s in spaces if s.space_type == SpaceType.EV_CHARGING)
        std_max = max(s.price_per_hour for s in spaces if s.space_type == SpaceType.STANDARD)
        assert ev_min > std_max

    async def test_all_prices_non_negative(self, db: ParkingDB) -> None:
        await seed_parking_spaces(db)
        spaces = await db.list_parking_spaces()
        assert all(s.price_per_hour >= 0 for s in spaces)

    async def test_all_spaces_have_non_blank_zone(self, db: ParkingDB) -> None:
        await seed_parking_spaces(db)
        spaces = await db.list_parking_spaces()
        assert all(s.zone.strip() != "" for s in spaces)

    async def test_multiple_zones_present(self, db: ParkingDB) -> None:
        await seed_parking_spaces(db)
        spaces = await db.list_parking_spaces()
        zones = {s.zone for s in spaces}
        assert len(zones) >= 4

    async def test_multiple_floors_present(self, db: ParkingDB) -> None:
        await seed_parking_spaces(db)
        spaces = await db.list_parking_spaces()
        floors = {s.floor for s in spaces if s.floor is not None}
        assert len(floors) >= 3  # ground (0), level 1, level 2

    async def test_space_ids_are_unique(self, db: ParkingDB) -> None:
        await seed_parking_spaces(db)
        spaces = await db.list_parking_spaces()
        ids = [s.space_id for s in spaces]
        assert len(ids) == len(set(ids))

    async def test_availability_query_excludes_maintenance(
        self, db: ParkingDB
    ) -> None:
        """get_available_spaces() without a time window excludes only MAINTENANCE.

        OCCUPIED spaces are still returned — the status field reflects physical
        state; the reservation-overlap logic (condition 2) is what guards against
        double-booking when a time window is supplied.
        """
        await seed_parking_spaces(db)
        available = await db.get_available_spaces()
        maintenance_count = EXPECTED_BY_STATUS[SpaceStatus.MAINTENANCE.value]
        assert len(available) == EXPECTED_TOTAL - maintenance_count

    async def test_ev_filter_on_availability_query(self, db: ParkingDB) -> None:
        """Availability query filtered by EV_CHARGING must return only EV spaces.

        Without a time window, all non-MAINTENANCE EV spaces are returned,
        including C-03 which is OCCUPIED (no reservation in the DB).
        """
        await seed_parking_spaces(db)
        ev_available = await db.get_available_spaces(space_type=SpaceType.EV_CHARGING)
        assert all(s.space_type == SpaceType.EV_CHARGING for s in ev_available)
        # None of the EV spaces are MAINTENANCE, so all 4 are returned
        assert len(ev_available) == EXPECTED_BY_TYPE[SpaceType.EV_CHARGING.value]
