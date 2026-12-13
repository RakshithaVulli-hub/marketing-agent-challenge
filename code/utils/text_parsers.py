"""General-purpose parsers for commercial terms and test constraints in text fields.

These parsers extract structured numeric quantities from standard English phrasing
in request questions and ad_limits reasons without referencing any specific IDs,
brands, or cases.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ParsedTestSpec:
    """Optional experiment cost and timing parameters extracted from text."""

    arm_floor_usd: float | None = None
    setup_fee_usd: float | None = None
    min_per_arm_count: int | None = None
    available_per_arm: int | None = None
    daily_per_arm: int | None = None
    review_days: int | None = None


_CONTRIBUTION_PATTERNS = [
    re.compile(
        r"contribution\s+(?:is|of)\s+\$(\d+(?:\.\d+)?)\s+per\s+qualifying",
        re.IGNORECASE,
    ),
    re.compile(
        r"\$(\d+(?:\.\d+)?)\s+per\s+qualifying\s+(?:order|unit|outcome)",
        re.IGNORECASE,
    ),
]

_AD_VALUE_PATTERN = re.compile(
    r"\$(\d+(?:\.\d+)?)\s+(?:per\s+qualifying\s+\w+\s+)?for\s+(ad_\d+)"
    r"(?:\s+and\s+\$(\d+(?:\.\d+)?)\s+for\s+(ad_\d+))?",
    re.IGNORECASE,
)

_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


def extract_contribution_per_outcome(text: str | None) -> float | None:
    """Extract a single per-outcome contribution amount in USD from a limit reason."""
    if not text:
        return None
    for pat in _CONTRIBUTION_PATTERNS:
        m = pat.search(text)
        if m:
            return float(m.group(1))
    return None


def extract_ad_specific_values(text: str | None) -> dict[str, float]:
    """Extract per-ad dollar terms such as '$22 per qualifying unit for ad_09 and $25 for ad_11'."""
    if not text:
        return {}
    result: dict[str, float] = {}
    for m in _AD_VALUE_PATTERN.finditer(text):
        result[m.group(2)] = float(m.group(1))
        if m.group(3) and m.group(4):
            result[m.group(4)] = float(m.group(3))
    # Also handle general pairs like "and $25 for ad_11" not immediately matched
    for m in re.finditer(r"\$(\d+(?:\.\d+)?)\s+for\s+(ad_\d+)", text, re.IGNORECASE):
        result.setdefault(m.group(2), float(m.group(1)))
    return result


def requires_complete_block(question: str | None) -> bool:
    """Return True when the request requires full-budget/all-or-nothing block bookings."""
    if not question:
        return False
    q = question.lower()
    markers = (
        "full-budget alternatives",
        "no partial blocks",
        "book at most one complete block",
        "use at most one",
    )
    return any(marker in q for marker in markers)


def extract_test_spec(text: str | None) -> ParsedTestSpec | None:
    """Extract test floor, setup fee, arm sample sizes, and review days when stated."""
    if not text:
        return None

    arm_floor = None
    m_floor = re.search(
        r"(?:media\s+floor\s+is|reserve\s+an\s+experiment\s+at)\s+\$(\d+(?:\.\d+)?)\s+(?:for\s+each|per)\s+arm",
        text,
        re.IGNORECASE,
    )
    if not m_floor:
        m_floor = re.search(
            r"\$(\d+(?:\.\d+)?)[- ]per[- ]arm",
            text,
            re.IGNORECASE,
        )
    if m_floor:
        arm_floor = float(m_floor.group(1))

    setup_fee = None
    m_fee = re.search(
        r"(?:setup|readout\s+setup|one-time\s+fee)\s+(?:is|of)\s+\$(\d+(?:\.\d+)?)",
        text,
        re.IGNORECASE,
    )
    if m_fee:
        setup_fee = float(m_fee.group(1))

    min_arm = None
    m_min = re.search(r"book\s+(\d+)\s+distinct\s+eligible", text, re.IGNORECASE)
    if m_min:
        min_arm = int(m_min.group(1))

    avail_arm = None
    m_avail = re.search(r"(\d+)\s+available\s+per\s+arm", text, re.IGNORECASE)
    if m_avail:
        avail_arm = int(m_avail.group(1))

    daily_arm = None
    m_daily = re.search(r"(\d+)\s+assigned\s+per\s+arm\s+per\s+day", text, re.IGNORECASE)
    if m_daily:
        daily_arm = int(m_daily.group(1))

    review_days = None
    m_rev = re.search(
        r"allow\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+days?\s+after\s+delivery",
        text,
        re.IGNORECASE,
    )
    if m_rev:
        raw = m_rev.group(1).lower()
        review_days = int(raw) if raw.isdigit() else _NUMBER_WORDS.get(raw)

    if all(
        v is None
        for v in (arm_floor, setup_fee, min_arm, avail_arm, daily_arm, review_days)
    ):
        return None

    return ParsedTestSpec(
        arm_floor_usd=arm_floor,
        setup_fee_usd=setup_fee,
        min_per_arm_count=min_arm,
        available_per_arm=avail_arm,
        daily_per_arm=daily_arm,
        review_days=review_days,
    )
