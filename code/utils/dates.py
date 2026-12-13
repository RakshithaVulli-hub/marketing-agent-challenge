"""ISO-8601 date parsing and temporal cutoff utilities."""

from __future__ import annotations

from datetime import date, timedelta


def parse_iso_date(value: str | None) -> date | None:
    """Parse a YYYY-MM-DD string into a date object, or return None."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    return date.fromisoformat(cleaned[:10])


def is_on_or_before(candidate: str | None, cutoff: str) -> bool:
    """Return True if candidate ISO date is non-empty and <= cutoff ISO date."""
    cand_d = parse_iso_date(candidate)
    cut_d = parse_iso_date(cutoff)
    if cand_d is None or cut_d is None:
        return False
    return cand_d <= cut_d


def is_after(candidate: str | None, cutoff: str) -> bool:
    """Return True if candidate ISO date is strictly after cutoff ISO date."""
    cand_d = parse_iso_date(candidate)
    cut_d = parse_iso_date(cutoff)
    if cand_d is None or cut_d is None:
        return False
    return cand_d > cut_d


def add_days(start_iso: str, days: int) -> str:
    """Add integer days to an ISO date string and return YYYY-MM-DD."""
    d = parse_iso_date(start_iso)
    if d is None:
        raise ValueError(f"Invalid ISO date: {start_iso!r}")
    return (d + timedelta(days=days)).isoformat()


def days_between(start_iso: str, end_iso: str) -> int:
    """Return signed day difference (end_iso - start_iso)."""
    d1 = parse_iso_date(start_iso)
    d2 = parse_iso_date(end_iso)
    if d1 is None or d2 is None:
        raise ValueError(f"Invalid ISO dates: {start_iso!r}, {end_iso!r}")
    return (d2 - d1).days
