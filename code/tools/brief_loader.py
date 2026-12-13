"""Campaign brief markdown parser indexed dynamically by campaign_id."""

from __future__ import annotations

import re
from pathlib import Path

from code.models import CampaignBrief


_CAMPAIGN_ID_RE = re.compile(r"`(campaign_\d+)`")


def _extract_bullet(text: str, label: str) -> str:
    pattern = re.compile(
        rf"^-\s+\*\*{re.escape(label)}\*\*\s*(.+)$",
        re.IGNORECASE | re.MULTILINE,
    )
    m = pattern.search(text)
    return m.group(1).strip() if m else ""


def _extract_section(text: str, heading: str) -> str:
    pattern = re.compile(
        rf"^##\s+{re.escape(heading)}\s*\n+(.*?)(?=^##\s+|\Z)",
        re.IGNORECASE | re.MULTILINE | re.DOTALL,
    )
    m = pattern.search(text)
    return m.group(1).strip() if m else ""


class CampaignBriefStore:
    """Loads and caches all campaign briefs under dataset/campaign_briefs/."""

    def __init__(self, briefs_dir: Path) -> None:
        self.briefs_dir = briefs_dir.resolve()
        self._by_campaign_id: dict[str, CampaignBrief] = {}
        self._load_all()

    def _load_all(self) -> None:
        if not self.briefs_dir.is_dir():
            raise FileNotFoundError(
                f"Campaign briefs directory not found: {self.briefs_dir}"
            )
        for path in sorted(self.briefs_dir.glob("*.md")):
            raw = path.read_text(encoding="utf-8")
            m_id = _CAMPAIGN_ID_RE.search(raw)
            if not m_id:
                continue
            campaign_id = m_id.group(1)
            title_match = re.search(r"^#\s+(.+)$", raw, re.MULTILINE)
            title = title_match.group(1).strip() if title_match else path.stem
            brief = CampaignBrief(
                campaign_id=campaign_id,
                title=title,
                file_name=path.name,
                about=_extract_section(raw, "What the campaign is about"),
                primary_metric_text=_extract_bullet(raw, "Primary metric"),
                qualifying_outcome_text=_extract_bullet(raw, "Qualifying outcome"),
                total_budget_text=_extract_bullet(raw, "Total budget"),
                testing_allowance_text=_extract_bullet(raw, "Testing allowance"),
                decision_deadline_text=_extract_bullet(raw, "Decision deadline"),
                raw_markdown=raw,
            )
            self._by_campaign_id[campaign_id] = brief

    def get(self, campaign_id: str) -> CampaignBrief:
        """Retrieve a parsed campaign brief by campaign_id."""
        if campaign_id not in self._by_campaign_id:
            raise KeyError(f"Campaign brief not found for {campaign_id!r}")
        return self._by_campaign_id[campaign_id]

    def list_campaign_ids(self) -> list[str]:
        """Return all indexed campaign IDs."""
        return sorted(self._by_campaign_id.keys())
