"""Read-only SQLite connection and CSV request loading helpers."""

from __future__ import annotations

import csv
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from code.models import MarketingRequest, ObjectiveType, SecondaryOperator


DB_NAMES = (
    "case_scopes",
    "ads",
    "ad_limits",
    "delivery_report",
    "outcome_reports",
    "secondary_reports",
    "ab_tests",
    "video_segment_metrics",
)


class ReadOnlyDatabasePool:
    """Provides strictly read-only SQLite connections using ?mode=ro URI mode."""

    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = dataset_dir.resolve()
        self._db_paths: dict[str, Path] = {}
        for name in DB_NAMES:
            path = self.dataset_dir / f"{name}.sqlite"
            if not path.is_file():
                raise FileNotFoundError(f"Missing SQLite database: {path}")
            self._db_paths[name] = path

    @contextmanager
    def connect(self, db_name: str) -> Iterator[sqlite3.Connection]:
        """Open a short-lived read-only SQLite connection."""
        if db_name not in self._db_paths:
            raise KeyError(f"Unknown database {db_name!r}. Valid: {DB_NAMES}")
        uri = f"{self._db_paths[db_name].as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()


def _parse_opt_float(val: str | None) -> float | None:
    if val is None:
        return None
    stripped = val.strip()
    return float(stripped) if stripped else None


def load_marketing_requests(csv_path: Path) -> list[MarketingRequest]:
    """Load marketing requests from a CSV file into validated MarketingRequest models."""
    requests: list[MarketingRequest] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            requests.append(
                MarketingRequest(
                    case_id=row["case_id"].strip(),
                    campaign_id=row["campaign_id"].strip(),
                    question=row["question"].strip(),
                    as_of=row["as_of"].strip(),
                    decision_deadline=row["decision_deadline"].strip(),
                    budget_usd=float(row["budget_usd"]),
                    objective=ObjectiveType(row["objective"].strip()),
                    success_event=row["success_event"].strip(),
                    outcome_value_usd=_parse_opt_float(row.get("outcome_value_usd")),
                    incentive_cost_usd=_parse_opt_float(row.get("incentive_cost_usd")),
                    secondary_metric=row["secondary_metric"].strip(),
                    secondary_operator=SecondaryOperator(
                        row["secondary_operator"].strip()
                    ),
                    secondary_limit_pct=float(row["secondary_limit_pct"]),
                )
            )
    return requests
