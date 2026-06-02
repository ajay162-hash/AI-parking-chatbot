"""Async SQLite data-access layer for dynamic parking data.

Responsibilities
----------------
- Manage ``parking_spaces`` and ``reservations`` tables.
- Provide typed async CRUD for :class:`~parking_chatbot.models.ParkingSpace`
  and :class:`~parking_chatbot.models.Reservation`.
- Expose an availability query that applies interval-overlap detection so
  the booking agent can find genuinely free spaces.

Architecture notes
------------------
- Uses ``aiosqlite`` for non-blocking I/O compatible with LangGraph's async
  event loop.
- Every public method acquires its own connection via the ``_connection``
  async context manager — no long-lived connection is held between calls.
- Datetimes are stored as ISO-8601 strings (UTC, always timezone-aware).
- The DB file and its parent directory are created automatically on the
  first :meth:`ParkingDB.init_schema` call.
- Foreign-key enforcement is enabled per connection via ``PRAGMA``.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import AsyncIterator, Optional

import aiosqlite

from parking_chatbot.models import (
    ParkingSpace,
    Reservation,
    ReservationStatus,
    SpaceStatus,
    SpaceType,
    UserDetails,
)

# ─── DDL ─────────────────────────────────────────────────────────────────────

_DDL_PARKING_SPACES = """
CREATE TABLE IF NOT EXISTS parking_spaces (
    space_id       TEXT PRIMARY KEY,
    zone           TEXT NOT NULL,
    space_type     TEXT NOT NULL,
    status         TEXT NOT NULL DEFAULT 'AVAILABLE',
    price_per_hour REAL NOT NULL CHECK (price_per_hour >= 0),
    floor          INTEGER,
    notes          TEXT
);
"""

_DDL_RESERVATIONS = """
CREATE TABLE IF NOT EXISTS reservations (
    reservation_id TEXT PRIMARY KEY,
    space_id       TEXT NOT NULL REFERENCES parking_spaces(space_id),
    user_name      TEXT NOT NULL,
    user_surname   TEXT NOT NULL,
    car_number     TEXT NOT NULL,
    start_time     TEXT NOT NULL,
    end_time       TEXT NOT NULL,
    status         TEXT NOT NULL DEFAULT 'PENDING',
    created_at     TEXT NOT NULL
);
"""

# Index to speed up the availability overlap query.
_DDL_IDX_RESERVATIONS = """
CREATE INDEX IF NOT EXISTS idx_reservations_space_time
    ON reservations (space_id, start_time, end_time);
"""


class ParkingDB:
    """Async data-access object for the parking reservation SQLite database.

    Parameters
    ----------
    db_path:
        Path to the SQLite database file.  The parent directory is created
        automatically by :meth:`init_schema` when it does not exist.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    # ── Connection management ─────────────────────────────────────────────────

    @asynccontextmanager
    async def _connection(self) -> AsyncIterator[aiosqlite.Connection]:
        """Yield a configured ``aiosqlite`` connection.

        Sets ``row_factory`` so rows behave like dicts, and enables
        foreign-key enforcement for the duration of the connection.
        """
        async with aiosqlite.connect(str(self.db_path)) as conn:
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA foreign_keys = ON")
            yield conn

    # ── Row → Model converters ────────────────────────────────────────────────

    @staticmethod
    def _row_to_space(row: aiosqlite.Row) -> ParkingSpace:
        """Convert a ``parking_spaces`` DB row to a :class:`ParkingSpace`."""
        return ParkingSpace(
            space_id=row["space_id"],
            zone=row["zone"],
            space_type=SpaceType(row["space_type"]),
            status=SpaceStatus(row["status"]),
            price_per_hour=row["price_per_hour"],
            floor=row["floor"],
            notes=row["notes"],
        )

    @staticmethod
    def _row_to_reservation(row: aiosqlite.Row) -> Reservation:
        """Convert a ``reservations`` DB row to a :class:`Reservation`."""
        return Reservation(
            reservation_id=row["reservation_id"],
            user_details=UserDetails(
                name=row["user_name"],
                surname=row["user_surname"],
                car_number=row["car_number"],
            ),
            space_id=row["space_id"],
            start_time=datetime.fromisoformat(row["start_time"]),
            end_time=datetime.fromisoformat(row["end_time"]),
            status=ReservationStatus(row["status"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    # ── Schema ────────────────────────────────────────────────────────────────

    async def init_schema(self) -> None:
        """Create the DB file, parent directories, and tables.

        Uses ``CREATE TABLE IF NOT EXISTS`` — safe to call multiple times.
        """
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        async with self._connection() as conn:
            await conn.execute(_DDL_PARKING_SPACES)
            await conn.execute(_DDL_RESERVATIONS)
            await conn.execute(_DDL_IDX_RESERVATIONS)
            await conn.commit()

    # ── Parking spaces ────────────────────────────────────────────────────────

    async def add_parking_space(self, space: ParkingSpace) -> None:
        """Insert a parking space into the database.

        Parameters
        ----------
        space:
            The :class:`~parking_chatbot.models.ParkingSpace` to persist.

        Raises
        ------
        aiosqlite.IntegrityError
            If a space with the same ``space_id`` already exists.
        """
        async with self._connection() as conn:
            await conn.execute(
                """
                INSERT INTO parking_spaces
                    (space_id, zone, space_type, status, price_per_hour, floor, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    space.space_id,
                    space.zone,
                    space.space_type.value,
                    space.status.value,
                    space.price_per_hour,
                    space.floor,
                    space.notes,
                ),
            )
            await conn.commit()

    async def get_parking_space(self, space_id: str) -> Optional[ParkingSpace]:
        """Retrieve a single parking space by ID.

        Parameters
        ----------
        space_id:
            Unique identifier of the space.

        Returns
        -------
        ParkingSpace | None
            The matching space, or ``None`` if not found.
        """
        async with self._connection() as conn:
            async with conn.execute(
                "SELECT * FROM parking_spaces WHERE space_id = ?",
                (space_id,),
            ) as cursor:
                row = await cursor.fetchone()
                return self._row_to_space(row) if row else None

    async def list_parking_spaces(
        self,
        status: Optional[SpaceStatus] = None,
    ) -> list[ParkingSpace]:
        """Return all parking spaces, optionally filtered by status.

        Parameters
        ----------
        status:
            If provided, return only spaces with this
            :class:`~parking_chatbot.models.SpaceStatus`.

        Returns
        -------
        list[ParkingSpace]
            Spaces ordered by zone then space_id (empty list if none found).
        """
        async with self._connection() as conn:
            if status is not None:
                sql = (
                    "SELECT * FROM parking_spaces WHERE status = ?"
                    " ORDER BY zone, space_id"
                )
                params: tuple = (status.value,)
            else:
                sql = "SELECT * FROM parking_spaces ORDER BY zone, space_id"
                params = ()
            async with conn.execute(sql, params) as cursor:
                rows = await cursor.fetchall()
                return [self._row_to_space(r) for r in rows]

    async def update_space_status(
        self,
        space_id: str,
        status: SpaceStatus,
    ) -> bool:
        """Update the operational status of a parking space.

        Parameters
        ----------
        space_id:
            Identifier of the space to update.
        status:
            The new :class:`~parking_chatbot.models.SpaceStatus`.

        Returns
        -------
        bool
            ``True`` if a row was found and updated, ``False`` if not found.
        """
        async with self._connection() as conn:
            cursor = await conn.execute(
                "UPDATE parking_spaces SET status = ? WHERE space_id = ?",
                (status.value, space_id),
            )
            await conn.commit()
            return cursor.rowcount > 0

    # ── Reservations ─────────────────────────────────────────────────────────

    async def create_reservation(self, reservation: Reservation) -> None:
        """Insert a new reservation record.

        Parameters
        ----------
        reservation:
            The :class:`~parking_chatbot.models.Reservation` to persist.

        Raises
        ------
        aiosqlite.IntegrityError
            If a reservation with the same ``reservation_id`` already exists,
            or the referenced ``space_id`` does not exist in ``parking_spaces``.
        """
        ud = reservation.user_details
        async with self._connection() as conn:
            await conn.execute(
                """
                INSERT INTO reservations
                    (reservation_id, space_id, user_name, user_surname,
                     car_number, start_time, end_time, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    reservation.reservation_id,
                    reservation.space_id,
                    ud.name,
                    ud.surname,
                    ud.car_number,
                    reservation.start_time.isoformat(),
                    reservation.end_time.isoformat(),
                    reservation.status.value,
                    reservation.created_at.isoformat(),
                ),
            )
            await conn.commit()

    async def get_reservation(self, reservation_id: str) -> Optional[Reservation]:
        """Retrieve a single reservation by ID.

        Parameters
        ----------
        reservation_id:
            Unique identifier of the reservation.

        Returns
        -------
        Reservation | None
            The matching reservation, or ``None`` if not found.
        """
        async with self._connection() as conn:
            async with conn.execute(
                "SELECT * FROM reservations WHERE reservation_id = ?",
                (reservation_id,),
            ) as cursor:
                row = await cursor.fetchone()
                return self._row_to_reservation(row) if row else None

    async def list_reservations(
        self,
        space_id: Optional[str] = None,
        status: Optional[ReservationStatus] = None,
    ) -> list[Reservation]:
        """Return reservations, optionally filtered by space and/or status.

        Parameters
        ----------
        space_id:
            If provided, return only reservations for this space.
        status:
            If provided, return only reservations with this status.

        Returns
        -------
        list[Reservation]
            Matching reservations ordered by ``start_time`` ascending.
        """
        conditions: list[str] = []
        params_list: list[str] = []

        if space_id is not None:
            conditions.append("space_id = ?")
            params_list.append(space_id)
        if status is not None:
            conditions.append("status = ?")
            params_list.append(status.value)

        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
        sql = f"SELECT * FROM reservations {where} ORDER BY start_time"

        async with self._connection() as conn:
            async with conn.execute(sql, tuple(params_list)) as cursor:
                rows = await cursor.fetchall()
                return [self._row_to_reservation(r) for r in rows]

    async def update_reservation_status(
        self,
        reservation_id: str,
        status: ReservationStatus,
    ) -> bool:
        """Transition a reservation to a new lifecycle status.

        Typical transitions::

            PENDING  → APPROVED | REFUSED
            APPROVED → COMPLETED

        Parameters
        ----------
        reservation_id:
            Identifier of the reservation to update.
        status:
            The new :class:`~parking_chatbot.models.ReservationStatus`.

        Returns
        -------
        bool
            ``True`` if a row was found and updated, ``False`` if not found.
        """
        async with self._connection() as conn:
            cursor = await conn.execute(
                "UPDATE reservations SET status = ? WHERE reservation_id = ?",
                (status.value, reservation_id),
            )
            await conn.commit()
            return cursor.rowcount > 0

    # ── Availability ──────────────────────────────────────────────────────────

    async def get_available_spaces(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        space_type: Optional[SpaceType] = None,
    ) -> list[ParkingSpace]:
        """Return spaces available for booking within the given time window.

        A space is considered available when **both** conditions hold:

        1. Its ``status`` is **not** ``MAINTENANCE``.
        2. No existing ``PENDING`` or ``APPROVED`` reservation for that space
           overlaps the requested time window.

        Overlap is defined by the standard interval test::

            existing.start_time < requested.end_time
            AND
            existing.end_time > requested.start_time

        Adjacent bookings (end of one == start of next) are **not** considered
        overlapping — back-to-back reservations are allowed.

        When ``start_time`` / ``end_time`` are ``None``, only condition (1)
        is applied (any non-maintenance space is returned).

        Parameters
        ----------
        start_time:
            Requested reservation start (UTC, timezone-aware).
        end_time:
            Requested reservation end (UTC, timezone-aware).
        space_type:
            If provided, restrict results to this space category.

        Returns
        -------
        list[ParkingSpace]
            Available spaces ordered by zone then space_id.
        """
        conditions = ["ps.status != 'MAINTENANCE'"]
        params_list: list[str] = []

        if space_type is not None:
            conditions.append("ps.space_type = ?")
            params_list.append(space_type.value)

        if start_time is not None and end_time is not None:
            # Exclude spaces whose active reservations overlap the window.
            conditions.append(
                """
                ps.space_id NOT IN (
                    SELECT r.space_id
                    FROM   reservations r
                    WHERE  r.status IN ('PENDING', 'APPROVED')
                      AND  r.start_time <  ?
                      AND  r.end_time   >  ?
                )
                """
            )
            # end_time / start_time order matches the SQL placeholders above.
            params_list.extend([end_time.isoformat(), start_time.isoformat()])

        where = "WHERE " + " AND ".join(conditions)
        sql = f"""
            SELECT ps.*
            FROM   parking_spaces ps
            {where}
            ORDER BY ps.zone, ps.space_id
        """

        async with self._connection() as conn:
            async with conn.execute(sql, tuple(params_list)) as cursor:
                rows = await cursor.fetchall()
                return [self._row_to_space(r) for r in rows]
