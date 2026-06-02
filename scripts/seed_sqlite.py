"""Seed script: populate SQLite with realistic sample parking spaces.

Run once to prepare the database for local development and chatbot testing::

    python scripts/seed_sqlite.py

Safe to re-run — spaces whose ``space_id`` already exists are silently
skipped, so the operation is idempotent.

The seeding logic lives in :func:`seed_parking_spaces`, which accepts any
:class:`~parking_chatbot.db.sqlite_db.ParkingDB` instance. This makes the
function importable and testable without touching the real database.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Make src/ importable when the script is executed directly.
_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from parking_chatbot.config import get_settings
from parking_chatbot.db.sqlite_db import ParkingDB
from parking_chatbot.models import ParkingSpace, SpaceStatus, SpaceType

# ── Seed data ─────────────────────────────────────────────────────────────────
# Fixed space_ids guarantee idempotency across multiple runs.
# Prices reflect space category (EV > STANDARD > COMPACT = DISABLED).

_SEED_SPACES: list[ParkingSpace] = [
    # ── Zone A  |  Ground floor  |  Standard + Compact ─────────────────────
    ParkingSpace(
        space_id="A-01", zone="A", floor=0,
        space_type=SpaceType.STANDARD, status=SpaceStatus.AVAILABLE,
        price_per_hour=3.00,
    ),
    ParkingSpace(
        space_id="A-02", zone="A", floor=0,
        space_type=SpaceType.STANDARD, status=SpaceStatus.AVAILABLE,
        price_per_hour=3.00,
    ),
    ParkingSpace(
        space_id="A-03", zone="A", floor=0,
        space_type=SpaceType.STANDARD, status=SpaceStatus.OCCUPIED,
        price_per_hour=3.00,
    ),
    ParkingSpace(
        space_id="A-04", zone="A", floor=0,
        space_type=SpaceType.COMPACT, status=SpaceStatus.AVAILABLE,
        price_per_hour=2.50,
    ),
    ParkingSpace(
        space_id="A-05", zone="A", floor=0,
        space_type=SpaceType.COMPACT, status=SpaceStatus.AVAILABLE,
        price_per_hour=2.50,
    ),

    # ── Zone B  |  Ground floor  |  Disabled-accessible + Standard ──────────
    ParkingSpace(
        space_id="B-01", zone="B", floor=0,
        space_type=SpaceType.STANDARD, status=SpaceStatus.AVAILABLE,
        price_per_hour=3.00,
    ),
    ParkingSpace(
        space_id="B-02", zone="B", floor=0,
        space_type=SpaceType.STANDARD, status=SpaceStatus.AVAILABLE,
        price_per_hour=3.00,
    ),
    ParkingSpace(
        space_id="B-03", zone="B", floor=0,
        space_type=SpaceType.DISABLED, status=SpaceStatus.AVAILABLE,
        price_per_hour=2.00, notes="Near main entrance",
    ),
    ParkingSpace(
        space_id="B-04", zone="B", floor=0,
        space_type=SpaceType.DISABLED, status=SpaceStatus.AVAILABLE,
        price_per_hour=2.00, notes="Near main entrance",
    ),
    ParkingSpace(
        space_id="B-05", zone="B", floor=0,
        space_type=SpaceType.STANDARD, status=SpaceStatus.MAINTENANCE,
        price_per_hour=3.00, notes="Resurfacing works — temporarily out of service",
    ),

    # ── Zone C  |  Level 1  |  EV charging + Standard ───────────────────────
    ParkingSpace(
        space_id="C-01", zone="C", floor=1,
        space_type=SpaceType.EV_CHARGING, status=SpaceStatus.AVAILABLE,
        price_per_hour=5.00, notes="22 kW Type-2 charger",
    ),
    ParkingSpace(
        space_id="C-02", zone="C", floor=1,
        space_type=SpaceType.EV_CHARGING, status=SpaceStatus.AVAILABLE,
        price_per_hour=5.00, notes="22 kW Type-2 charger",
    ),
    ParkingSpace(
        space_id="C-03", zone="C", floor=1,
        space_type=SpaceType.EV_CHARGING, status=SpaceStatus.OCCUPIED,
        price_per_hour=5.00, notes="50 kW CCS fast charger",
    ),
    ParkingSpace(
        space_id="C-04", zone="C", floor=1,
        space_type=SpaceType.STANDARD, status=SpaceStatus.AVAILABLE,
        price_per_hour=3.50,
    ),
    ParkingSpace(
        space_id="C-05", zone="C", floor=1,
        space_type=SpaceType.STANDARD, status=SpaceStatus.AVAILABLE,
        price_per_hour=3.50,
    ),

    # ── Zone D  |  Level 2  |  Mixed types ───────────────────────────────────
    ParkingSpace(
        space_id="D-01", zone="D", floor=2,
        space_type=SpaceType.COMPACT, status=SpaceStatus.AVAILABLE,
        price_per_hour=2.50,
    ),
    ParkingSpace(
        space_id="D-02", zone="D", floor=2,
        space_type=SpaceType.COMPACT, status=SpaceStatus.AVAILABLE,
        price_per_hour=2.50,
    ),
    ParkingSpace(
        space_id="D-03", zone="D", floor=2,
        space_type=SpaceType.STANDARD, status=SpaceStatus.AVAILABLE,
        price_per_hour=3.00,
    ),
    ParkingSpace(
        space_id="D-04", zone="D", floor=2,
        space_type=SpaceType.EV_CHARGING, status=SpaceStatus.AVAILABLE,
        price_per_hour=5.00, notes="22 kW Type-2 charger",
    ),
    ParkingSpace(
        space_id="D-05", zone="D", floor=2,
        space_type=SpaceType.DISABLED, status=SpaceStatus.AVAILABLE,
        price_per_hour=2.00, notes="Near lift",
    ),
]

# Expected distribution (used by tests for assertion constants).
EXPECTED_TOTAL = len(_SEED_SPACES)           # 20
EXPECTED_BY_TYPE: dict[str, int] = {
    SpaceType.STANDARD.value:    9,
    SpaceType.COMPACT.value:     4,
    SpaceType.DISABLED.value:    3,
    SpaceType.EV_CHARGING.value: 4,
}
EXPECTED_BY_STATUS: dict[str, int] = {
    SpaceStatus.AVAILABLE.value:   17,
    SpaceStatus.OCCUPIED.value:     2,
    SpaceStatus.MAINTENANCE.value:  1,
}

# ── Core seeding function ─────────────────────────────────────────────────────


async def seed_parking_spaces(db: ParkingDB) -> dict[str, int]:
    """Insert seed spaces that do not yet exist in *db*.

    Each space is identified by its ``space_id``.  If a space with the same
    ID already exists it is skipped — making this function idempotent.

    Parameters
    ----------
    db:
        An initialised :class:`~parking_chatbot.db.sqlite_db.ParkingDB`
        instance (schema must already exist).

    Returns
    -------
    dict[str, int]
        Summary with keys ``inserted``, ``skipped``, and ``total``
        (total spaces in the DB after seeding).
    """
    inserted = 0
    skipped = 0

    for space in _SEED_SPACES:
        existing = await db.get_parking_space(space.space_id)
        if existing is None:
            await db.add_parking_space(space)
            inserted += 1
        else:
            skipped += 1

    all_spaces = await db.list_parking_spaces()
    return {"inserted": inserted, "skipped": skipped, "total": len(all_spaces)}


# ── CLI entry point ───────────────────────────────────────────────────────────


async def _main() -> None:
    settings = get_settings()
    db = ParkingDB(db_path=settings.sqlite_path)
    await db.init_schema()

    summary = await seed_parking_spaces(db)

    sep = "─" * 52
    print(f"\n{sep}")
    print("  SQLite Seed — Parking Spaces")
    print(sep)
    print(f"  Inserted : {summary['inserted']:>3} new spaces")
    print(f"  Skipped  : {summary['skipped']:>3} already existed")
    print(f"  Total    : {summary['total']:>3} spaces in DB")
    print(f"  DB path  : {settings.sqlite_path}")
    print(sep)

    all_spaces = await db.list_parking_spaces()
    type_counts: dict[str, int] = {}
    status_counts: dict[str, int] = {}
    for s in all_spaces:
        type_counts[s.space_type.value] = type_counts.get(s.space_type.value, 0) + 1
        status_counts[s.status.value] = status_counts.get(s.status.value, 0) + 1

    print("\n  By type:")
    for t, c in sorted(type_counts.items()):
        print(f"    {t:<16} {c:>2}")
    print("\n  By status:")
    for st, c in sorted(status_counts.items()):
        print(f"    {st:<16} {c:>2}")
    print()


if __name__ == "__main__":
    asyncio.run(_main())
