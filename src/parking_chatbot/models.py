"""Core Pydantic v2 data models for the Parking Space Reservation Chatbot.

These models are the single source of truth for all data shapes used by:

- The SQLite persistence layer  (``db/sqlite_db.py``)
- The RAG agent tools           (``agent/tools.py``)
- The HITL agent                (Stage 2)
- The MCP server                (Stage 3)

Design rules
------------
- All IDs are UUID-based strings, auto-generated when omitted.
- Datetime fields use :data:`pydantic.AwareDatetime` — timezone-aware only.
- Sensitive fields (``car_number``) are validated here; redaction is
  the responsibility of the PII guardrail layer (``guardrails/pii_filter.py``).
- All validators are ``@classmethod`` and raise :class:`ValueError` so that
  Pydantic wraps them in a :class:`~pydantic.ValidationError`.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import AwareDatetime, BaseModel, Field, field_validator, model_validator


# ─────────────────────────────────────────────────────────────────────────────
# Enumerations
# ─────────────────────────────────────────────────────────────────────────────


class SpaceType(str, Enum):
    """Physical category of a parking space."""

    STANDARD = "STANDARD"
    COMPACT = "COMPACT"
    DISABLED = "DISABLED"
    EV_CHARGING = "EV_CHARGING"


class SpaceStatus(str, Enum):
    """Operational / availability status of a parking space."""

    AVAILABLE = "AVAILABLE"
    OCCUPIED = "OCCUPIED"
    RESERVED = "RESERVED"
    MAINTENANCE = "MAINTENANCE"


class ReservationStatus(str, Enum):
    """Lifecycle status of a parking-space reservation."""

    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REFUSED = "REFUSED"
    COMPLETED = "COMPLETED"


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

# Car-plate pattern (applied after normalising to uppercase):
#   • Starts and ends with a letter or digit
#   • 1–8 alphanumeric / space / hyphen characters in between
#   • Total length: 3–10 characters
#
# Valid examples:  "AB 1234"  "ABC-123"  "XY12345"  "12 AB 345"
_CAR_PLATE_RE = re.compile(r"^[A-Z0-9][A-Z0-9 \-]{1,8}[A-Z0-9]$")


def _utc_now() -> datetime:
    """Return the current UTC datetime (timezone-aware)."""
    return datetime.now(tz=timezone.utc)


# ─────────────────────────────────────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────────────────────────────────────


class ParkingSpace(BaseModel):
    """A physical parking space in the facility.

    Attributes
    ----------
    space_id:
        Unique identifier, e.g. ``"A-01"`` or a UUID string.
        Auto-generated when not provided.
    zone:
        Named zone within the facility (e.g. ``"A"``, ``"Level-2"``).
        Leading/trailing whitespace is stripped automatically.
    space_type:
        Physical category (standard, compact, disabled, EV-charging).
        Defaults to :attr:`SpaceType.STANDARD`.
    status:
        Current operational status.
        Defaults to :attr:`SpaceStatus.AVAILABLE`.
    price_per_hour:
        Hourly rental rate in the facility's default currency.  Must be ≥ 0.
    floor:
        Optional floor or level number (negative integers for underground).
    notes:
        Optional free-text annotation, maximum 500 characters.
    """

    space_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique space identifier (UUID or slot label such as 'A-01').",
    )
    zone: str = Field(
        ...,
        min_length=1,
        description="Named zone within the facility (e.g. 'A', 'Level-2').",
    )
    space_type: SpaceType = Field(
        default=SpaceType.STANDARD,
        description="Physical category of the parking space.",
    )
    status: SpaceStatus = Field(
        default=SpaceStatus.AVAILABLE,
        description="Current operational / availability status.",
    )
    price_per_hour: float = Field(
        ...,
        ge=0.0,
        description="Hourly rental rate (must be ≥ 0).  Currency is facility-defined.",
    )
    floor: Optional[int] = Field(
        default=None,
        description="Floor or level number; negative integers for underground.",
    )
    notes: Optional[str] = Field(
        default=None,
        max_length=500,
        description="Optional free-text annotation about this space.",
    )

    @field_validator("zone")
    @classmethod
    def zone_strip_and_not_blank(cls, v: str) -> str:
        """Strip surrounding whitespace and reject all-whitespace strings."""
        stripped = v.strip()
        if not stripped:
            raise ValueError("zone must not be blank or whitespace-only")
        return stripped


class UserDetails(BaseModel):
    """Personal details supplied by a user when making a reservation.

    Attributes
    ----------
    name:
        Given name(s), stripped of surrounding whitespace.
    surname:
        Family name, stripped of surrounding whitespace.
    car_number:
        Vehicle registration plate, normalised to uppercase.
        Accepted format: 3–10 characters consisting of letters, digits,
        spaces, and hyphens; must start and end with a letter or digit.
        Example valid values: ``"AB 1234"``, ``"ABC-123"``, ``"XY12345"``.
    """

    name: str = Field(
        ...,
        min_length=1,
        description="Given name(s) of the user.",
    )
    surname: str = Field(
        ...,
        min_length=1,
        description="Family name of the user.",
    )
    car_number: str = Field(
        ...,
        description=(
            "Vehicle registration plate.  Normalised to uppercase.  "
            "3–10 characters; only letters, digits, spaces, and hyphens; "
            "must start and end with a letter or digit."
        ),
    )

    @field_validator("name", "surname")
    @classmethod
    def strip_and_not_blank(cls, v: str) -> str:
        """Strip surrounding whitespace; reject all-whitespace strings."""
        stripped = v.strip()
        if not stripped:
            raise ValueError("name/surname must not be blank or whitespace-only")
        return stripped

    @field_validator("car_number")
    @classmethod
    def normalise_and_validate_plate(cls, v: str) -> str:
        """Normalise the plate to uppercase and validate its format."""
        normalised = v.strip().upper()
        if not _CAR_PLATE_RE.match(normalised):
            raise ValueError(
                f"'{v}' is not a valid car plate.  "
                "Required: 3–10 characters; letters, digits, spaces, hyphens; "
                "must start and end with a letter or digit."
            )
        return normalised


class Reservation(BaseModel):
    """A parking-space reservation record stored in SQLite.

    Attributes
    ----------
    reservation_id:
        UUID-based unique identifier; auto-generated when not supplied.
    user_details:
        Embedded personal details of the person who made the reservation.
    space_id:
        Identifier of the reserved :class:`ParkingSpace`.
    start_time:
        Timezone-aware UTC datetime when the reservation begins.
    end_time:
        Timezone-aware UTC datetime when the reservation ends.
        Must be strictly after ``start_time``.
    status:
        Lifecycle status; defaults to :attr:`ReservationStatus.PENDING`.
    created_at:
        Timezone-aware UTC datetime when this record was created.
        Auto-set to ``now(UTC)`` on construction.
    """

    reservation_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique reservation identifier (UUID).",
    )
    user_details: UserDetails = Field(
        ...,
        description="Personal details of the user who made the reservation.",
    )
    space_id: str = Field(
        ...,
        min_length=1,
        description="Identifier of the reserved parking space.",
    )
    start_time: AwareDatetime = Field(
        ...,
        description="Timezone-aware UTC datetime when the reservation begins.",
    )
    end_time: AwareDatetime = Field(
        ...,
        description="Timezone-aware UTC datetime when the reservation ends.",
    )
    status: ReservationStatus = Field(
        default=ReservationStatus.PENDING,
        description="Current lifecycle status of the reservation.",
    )
    created_at: AwareDatetime = Field(
        default_factory=_utc_now,
        description="UTC datetime when this record was created.",
    )

    @model_validator(mode="after")
    def end_must_be_after_start(self) -> "Reservation":
        """Ensure ``end_time`` is strictly later than ``start_time``."""
        if self.end_time <= self.start_time:
            raise ValueError(
                f"end_time ({self.end_time.isoformat()!r}) must be strictly "
                f"after start_time ({self.start_time.isoformat()!r})"
            )
        return self


class ReservationRequest(BaseModel):
    """Input DTO consumed by the booking agent tool.

    The LangGraph agent constructs a :class:`ReservationRequest` from user
    intent extracted during the conversation.  ``space_id`` may be omitted
    when the user expressed only a type preference; the agent will then
    query SQLite to find a matching available space.

    Attributes
    ----------
    user_details:
        Personal details of the requesting user.
    space_id:
        Explicit space identifier.  ``None`` = agent selects automatically.
    space_type_preference:
        Preferred space type when no specific ``space_id`` is supplied.
    start_time:
        Requested reservation start (timezone-aware UTC).
    end_time:
        Requested reservation end (timezone-aware UTC).
        Must be strictly after ``start_time``.
    """

    user_details: UserDetails = Field(
        ...,
        description="Personal details of the requesting user.",
    )
    space_id: Optional[str] = Field(
        default=None,
        description="Specific space requested; None means agent selects.",
    )
    space_type_preference: Optional[SpaceType] = Field(
        default=None,
        description="Preferred space type when no specific space is given.",
    )
    start_time: AwareDatetime = Field(
        ...,
        description="Requested reservation start (UTC).",
    )
    end_time: AwareDatetime = Field(
        ...,
        description="Requested reservation end (UTC).",
    )

    @model_validator(mode="after")
    def end_must_be_after_start(self) -> "ReservationRequest":
        """Ensure ``end_time`` is strictly later than ``start_time``."""
        if self.end_time <= self.start_time:
            raise ValueError(
                f"end_time ({self.end_time.isoformat()!r}) must be strictly "
                f"after start_time ({self.start_time.isoformat()!r})"
            )
        return self


class ReservationResult(BaseModel):
    """Output DTO returned by the booking agent tool.

    Attributes
    ----------
    success:
        ``True`` if the reservation was created or confirmed.
    reservation:
        The created :class:`Reservation`; ``None`` when ``success`` is ``False``.
    message:
        Human-readable message suitable for the chatbot response.
    error_code:
        Optional machine-readable error tag for programmatic handling
        (e.g. ``"SPACE_UNAVAILABLE"``, ``"INVALID_TIME_RANGE"``).
        ``None`` on success.
    """

    success: bool = Field(
        ...,
        description="True if the reservation was created successfully.",
    )
    reservation: Optional[Reservation] = Field(
        default=None,
        description="The created Reservation object; None on failure.",
    )
    message: str = Field(
        ...,
        description="Human-readable result message for the chatbot user.",
    )
    error_code: Optional[str] = Field(
        default=None,
        description="Machine-readable error code; None on success.",
    )
