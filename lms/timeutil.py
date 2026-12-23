"""ISO-8601 'Z' timestamp helpers (tasks store times as UTC strings)."""

from __future__ import annotations

import datetime as dt


def utcnow() -> dt.datetime:
    """Naive UTC now (the DB columns are naive UTC)."""
    return dt.datetime.now(dt.UTC).replace(tzinfo=None)


def to_iso_z(value: dt.datetime) -> str:
    return value.replace(microsecond=0).isoformat() + "Z"


def parse_iso(value: str) -> dt.datetime:
    """Parse '2025-12-10T13:00:00Z' / '+05:30' offsets into naive UTC. Raises ValueError."""
    if not isinstance(value, str) or not value:
        raise ValueError("dueAt must be an ISO-8601 string")
    parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(dt.UTC).replace(tzinfo=None)
    return parsed
