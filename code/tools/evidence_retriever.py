"""Read-only SQLite evidence retrieval layer with SQL-level as_of enforcement."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from code.models import (
    AbTestArmDelivery,
    AbTestComparison,
    AdCreative,
    AdLimit,
    CampaignBrief,
    CaseScope,
    DeliveryRecord,
    OutcomeReport,
    PeerBenchmark,
    SecondaryReport,
    VideoSegmentMetric,
)
from code.utils.dates import parse_iso_date

from .brief_loader import CampaignBriefStore
from .db_connection import ReadOnlyDatabasePool


_VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi"}
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}

_NON_POOLABLE_MARKERS = (
    "cannot clear household overlap",
    "cannot be joined back",
    "automatic audience expansion",
    "no cross-list receipt or shopper key has been signed off",
    "do not share the first-install eligibility check",
)


def _format_ms_timestamp(start_ms: int, end_ms: int) -> str:
    def _fmt(ms: int) -> str:
        total_sec = ms / 1000.0
        mins = int(total_sec // 60)
        rem = total_sec - mins * 60
        if ms % 1000 == 0:
            return f"{mins:02d}:{int(rem):02d}"
        return f"{mins:02d}:{rem:04.1f}"

    return f"{_fmt(start_ms)}–{_fmt(end_ms)}"


def _validate_as_of(as_of: str) -> str:
    parsed = parse_iso_date(as_of)
    if parsed is None:
        raise ValueError(f"Invalid as_of cutoff date: {as_of!r}")
    return parsed.isoformat()


def _placeholders(items: Iterable[str]) -> tuple[str, list[str]]:
    values = list(items)
    if not values:
        return "", []
    return ",".join("?" for _ in values), values


class EvidenceRetriever:
    """Parameterized, read-only SQLite retriever enforcing as_of cutoffs in SQL."""

    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = dataset_dir.resolve()
        self.pool = ReadOnlyDatabasePool(self.dataset_dir)
        self.briefs = CampaignBriefStore(self.dataset_dir / "campaign_briefs")

    def get_campaign_brief(self, campaign_id: str) -> CampaignBrief:
        """Retrieve the shared brief for campaign_id."""
        return self.briefs.get(campaign_id)

    def get_case_scopes(
        self, case_id: str, *, eligible_only: bool = False
    ) -> list[CaseScope]:
        """Retrieve all scopes (or only eligible=1) belonging to case_id."""
        sql = (
            "SELECT scope_id, case_id, country, region, audience, platform, channel, "
            "device, os, language, age_band, eligible, max_spend_usd "
            "FROM case_scopes WHERE case_id = ?"
        )
        params: list[object] = [case_id]
        if eligible_only:
            sql += " AND eligible = 1"
        sql += " ORDER BY scope_id"

        with self.pool.connect("case_scopes") as conn:
            rows = conn.execute(sql, params).fetchall()
        return [CaseScope(**dict(r)) for r in rows]

    def _build_ad_creative(self, row_dict: dict) -> AdCreative:
        raw_media = row_dict.get("media_path") or ""
        parts = [p.strip() for p in raw_media.splitlines() if p.strip()]
        existing: list[str] = []
        missing: list[str] = []
        for rel in parts:
            full = (self.dataset_dir / rel).resolve()
            # Ensure path stays inside dataset_dir
            if self.dataset_dir in full.parents and full.is_file():
                existing.append(rel)
            else:
                missing.append(rel)

        if not parts:
            media_type = "text_only"
        elif any(Path(p).suffix.lower() in _VIDEO_EXTS for p in parts):
            media_type = "video"
        elif len(parts) > 1:
            media_type = "carousel"
        elif any(Path(p).suffix.lower() in _IMAGE_EXTS for p in parts):
            media_type = "image"
        else:
            media_type = "unknown"

        return AdCreative(
            **row_dict,
            media_files=parts,
            media_type=media_type,
            existing_media_files=existing,
            missing_media_files=missing,
        )

    def get_ads_by_ids(self, ad_ids: Iterable[str]) -> dict[str, AdCreative]:
        """Retrieve creative metadata and parsed media paths for a set of ad_ids."""
        ph, vals = _placeholders(sorted(set(ad_ids)))
        if not vals:
            return {}
        sql = (
            "SELECT ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand "
            f"FROM ads WHERE ad_id IN ({ph}) ORDER BY ad_id"
        )
        with self.pool.connect("ads") as conn:
            rows = conn.execute(sql, vals).fetchall()
        return {r["ad_id"]: self._build_ad_creative(dict(r)) for r in rows}

    def get_campaign_ads(
        self, campaign_id: str, *, include_peer: bool = False
    ) -> list[AdCreative]:
        """Retrieve all ads associated with a campaign_id (optionally including peers)."""
        sql = (
            "SELECT ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand "
            "FROM ads WHERE campaign_id = ?"
        )
        params: list[object] = [campaign_id]
        if not include_peer:
            sql += " AND ad_source = 'campaign'"
        sql += " ORDER BY ad_id"
        with self.pool.connect("ads") as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._build_ad_creative(dict(r)) for r in rows]

    def get_deliveries_for_scopes(
        self, scope_ids: Iterable[str], as_of: str
    ) -> list[DeliveryRecord]:
        """Retrieve historical deliveries on scope_ids with delivery_date <= as_of."""
        cutoff = _validate_as_of(as_of)
        ph, vals = _placeholders(sorted(set(scope_ids)))
        if not vals:
            return []
        sql = (
            "SELECT delivery_id, scope_id, delivery_date, impressions, clicks, "
            "interactions, video_starts, spend_usd, ad_id "
            f"FROM delivery_report WHERE scope_id IN ({ph}) AND delivery_date <= ? "
            "ORDER BY delivery_date ASC, delivery_id ASC"
        )
        with self.pool.connect("delivery_report") as conn:
            rows = conn.execute(sql, [*vals, cutoff]).fetchall()
        return [DeliveryRecord(**dict(r)) for r in rows]

    def get_outcome_reports(
        self,
        delivery_ids: Iterable[str],
        as_of: str,
        *,
        event: str | None = None,
        stage: str | None = None,
    ) -> list[OutcomeReport]:
        """Retrieve outcome/funnel snapshots with reported_on <= as_of in SQL."""
        cutoff = _validate_as_of(as_of)
        ph, vals = _placeholders(sorted(set(delivery_ids)))
        if not vals:
            return []
        sql = (
            "SELECT report_id, delivery_id, event, stage, count, reported_on, "
            "settles_on, measurement_definition "
            f"FROM outcome_reports WHERE delivery_id IN ({ph}) AND reported_on <= ?"
        )
        params: list[object] = [*vals, cutoff]
        if event is not None:
            sql += " AND event = ?"
            params.append(event)
        if stage is not None:
            sql += " AND stage = ?"
            params.append(stage)
        sql += " ORDER BY delivery_id ASC, reported_on ASC, report_id ASC"

        with self.pool.connect("outcome_reports") as conn:
            rows = conn.execute(sql, params).fetchall()
        return [OutcomeReport(**dict(r)) for r in rows]

    def get_secondary_reports(
        self,
        delivery_ids: Iterable[str],
        as_of: str,
        *,
        metric: str | None = None,
    ) -> list[SecondaryReport]:
        """Retrieve secondary metric snapshots with reported_on <= as_of in SQL."""
        cutoff = _validate_as_of(as_of)
        ph, vals = _placeholders(sorted(set(delivery_ids)))
        if not vals:
            return []
        sql = (
            "SELECT report_id, delivery_id, metric, numerator, denominator, "
            "window_days, reported_on, settles_on "
            f"FROM secondary_reports WHERE delivery_id IN ({ph}) AND reported_on <= ?"
        )
        params: list[object] = [*vals, cutoff]
        if metric is not None:
            sql += " AND metric = ?"
            params.append(metric)
        sql += " ORDER BY delivery_id ASC, reported_on ASC, report_id ASC"

        with self.pool.connect("secondary_reports") as conn:
            rows = conn.execute(sql, params).fetchall()
        return [SecondaryReport(**dict(r)) for r in rows]

    def get_ad_limits(self, scope_ids: Iterable[str], as_of: str) -> list[AdLimit]:
        """Retrieve active ad limits with reported_on <= as_of AND effective_on <= as_of."""
        cutoff = _validate_as_of(as_of)
        ph, vals = _placeholders(sorted(set(scope_ids)))
        if not vals:
            return []
        sql = (
            "SELECT limit_id, scope_id, ad_id, max_spend_usd, remaining_capacity, "
            "effective_on, reported_on, reason "
            f"FROM ad_limits WHERE scope_id IN ({ph}) "
            "AND reported_on <= ? AND effective_on <= ? "
            "ORDER BY effective_on ASC, reported_on ASC, limit_id ASC"
        )
        with self.pool.connect("ad_limits") as conn:
            rows = conn.execute(sql, [*vals, cutoff, cutoff]).fetchall()
        return [AdLimit(**dict(r)) for r in rows]

    def get_latest_active_ad_limits(
        self, scope_ids: Iterable[str], as_of: str
    ) -> dict[tuple[str, str], AdLimit]:
        """Return the latest active AdLimit per (scope_id, ad_id) as of cutoff."""
        limits = self.get_ad_limits(scope_ids, as_of)
        latest: dict[tuple[str, str], AdLimit] = {}
        for lim in limits:
            # Ordered ascending by effective_on, reported_on, limit_id
            latest[(lim.scope_id, lim.ad_id)] = lim
        return latest

    def get_ab_tests(
        self, delivery_ids: Iterable[str], as_of: str
    ) -> list[AbTestComparison]:
        """Retrieve completed A/B comparisons touching delivery_ids with reported_on <= as_of."""
        cutoff = _validate_as_of(as_of)
        ph, vals = _placeholders(sorted(set(delivery_ids)))
        if not vals:
            return []

        # First find comparison_ids linked to any of these deliveries and visible by cutoff
        sql_ids = (
            "SELECT DISTINCT comparison_id FROM ab_tests "
            f"WHERE delivery_id IN ({ph}) AND reported_on <= ? "
            "ORDER BY comparison_id ASC"
        )
        with self.pool.connect("ab_tests") as conn:
            comp_ids = [
                r["comparison_id"] for r in conn.execute(sql_ids, [*vals, cutoff])
            ]
            if not comp_ids:
                return []
            c_ph, c_vals = _placeholders(comp_ids)
            sql_all = (
                "SELECT comparison_id, arm_id, delivery_id, assignment_method, "
                "changed_element, held_fixed, reported_on "
                f"FROM ab_tests WHERE comparison_id IN ({c_ph}) AND reported_on <= ? "
                "ORDER BY comparison_id ASC, arm_id ASC, delivery_id ASC"
            )
            ab_rows = [dict(r) for r in conn.execute(sql_all, [*c_vals, cutoff])]

        # Join ad_id/scope_id from delivery_report (also enforcing delivery_date <= cutoff)
        all_deliv_ids = sorted({r["delivery_id"] for r in ab_rows})
        d_ph, d_vals = _placeholders(all_deliv_ids)
        deliv_meta: dict[str, tuple[str, str]] = {}
        if d_vals:
            with self.pool.connect("delivery_report") as conn:
                for r in conn.execute(
                    f"SELECT delivery_id, ad_id, scope_id FROM delivery_report "
                    f"WHERE delivery_id IN ({d_ph}) AND delivery_date <= ?",
                    [*d_vals, cutoff],
                ):
                    deliv_meta[r["delivery_id"]] = (r["ad_id"], r["scope_id"])

        by_comp: dict[str, list[AbTestArmDelivery]] = {}
        for r in ab_rows:
            ad_id, scope_id = deliv_meta.get(r["delivery_id"], (None, None))
            item = AbTestArmDelivery(**r, ad_id=ad_id, scope_id=scope_id)
            by_comp.setdefault(item.comparison_id, []).append(item)

        comparisons: list[AbTestComparison] = []
        for comp_id, items in sorted(by_comp.items()):
            arms: dict[str, list[AbTestArmDelivery]] = {}
            for item in items:
                arms.setdefault(item.arm_id, []).append(item)
            has_multi = any(len(v) > 1 for v in arms.values())

            combined_assign = " ".join(x.assignment_method.lower() for x in items)
            is_poolable = True
            pooling_note = None
            if has_multi:
                if any(m in combined_assign for m in _NON_POOLABLE_MARKERS):
                    is_poolable = False
                    pooling_note = (
                        "Multi-delivery arm contains non-disjoint, unlinked, or "
                        "expanded-audience deliveries; do not blindly pool counts."
                    )
                else:
                    pooling_note = (
                        "Multi-delivery arm uses disjoint/reconciled roster or "
                        "matched experiment export."
                    )

            # Prefer treatment arm's changed_element description if available
            changed = items[-1].changed_element
            for it in items:
                if "arm b contains the change" in it.changed_element.lower() or it.arm_id != "arm_01":
                    changed = it.changed_element
                    break

            comparisons.append(
                AbTestComparison(
                    comparison_id=comp_id,
                    reported_on=max(x.reported_on for x in items),
                    changed_element=changed,
                    held_fixed=items[0].held_fixed,
                    arms=arms,
                    has_multi_delivery_arm=has_multi,
                    is_poolable=is_poolable,
                    pooling_note=pooling_note,
                )
            )
        return comparisons

    def get_video_segment_metrics(
        self, delivery_ids: Iterable[str], as_of: str
    ) -> dict[str, list[VideoSegmentMetric]]:
        """Retrieve video segment playback/CTA metrics with reported_on <= as_of."""
        cutoff = _validate_as_of(as_of)
        ph, vals = _placeholders(sorted(set(delivery_ids)))
        if not vals:
            return {}
        sql = (
            "SELECT segment_report_id, delivery_id, segment_start_ms, segment_end_ms, "
            "playbacks_at_start, playbacks_at_end, cta_clicks, reported_on "
            f"FROM video_segment_metrics WHERE delivery_id IN ({ph}) AND reported_on <= ? "
            "ORDER BY delivery_id ASC, segment_start_ms ASC, segment_report_id ASC"
        )
        with self.pool.connect("video_segment_metrics") as conn:
            rows = conn.execute(sql, [*vals, cutoff]).fetchall()

        grouped: dict[str, list[VideoSegmentMetric]] = {}
        for r in rows:
            d = dict(r)
            starts = d["playbacks_at_start"]
            ends = d["playbacks_at_end"]
            clicks = d["cta_clicks"]
            retention = round((ends / starts) * 100.0, 2) if starts > 0 else None
            ctr_100 = (
                round((clicks / starts) * 100.0, 2)
                if starts > 0 and clicks is not None
                else None
            )
            seg = VideoSegmentMetric(
                **d,
                timestamp_label=_format_ms_timestamp(
                    d["segment_start_ms"], d["segment_end_ms"]
                ),
                retention_pct=retention,
                cta_clicks_per_100_starts=ctr_100,
            )
            grouped.setdefault(seg.delivery_id, []).append(seg)
        return grouped

    def get_peer_benchmarks(
        self, campaign_id: str, as_of: str
    ) -> list[PeerBenchmark]:
        """Retrieve peer creatives and their cutoff-valid deliveries/reports for campaign_id."""
        cutoff = _validate_as_of(as_of)
        with self.pool.connect("ads") as conn:
            peer_ad_rows = conn.execute(
                "SELECT ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand "
                "FROM ads WHERE campaign_id = ? AND ad_source = 'peer' ORDER BY ad_id",
                (campaign_id,),
            ).fetchall()
        if not peer_ad_rows:
            return []

        peer_ads = {
            r["ad_id"]: self._build_ad_creative(dict(r)) for r in peer_ad_rows
        }
        a_ph, a_vals = _placeholders(sorted(peer_ads.keys()))
        with self.pool.connect("delivery_report") as conn:
            deliv_rows = [
                DeliveryRecord(**dict(r))
                for r in conn.execute(
                    "SELECT delivery_id, scope_id, delivery_date, impressions, clicks, "
                    "interactions, video_starts, spend_usd, ad_id "
                    f"FROM delivery_report WHERE ad_id IN ({a_ph}) AND delivery_date <= ? "
                    "ORDER BY delivery_date ASC, delivery_id ASC",
                    [*a_vals, cutoff],
                )
            ]
        if not deliv_rows:
            return []

        s_ph, s_vals = _placeholders(sorted({d.scope_id for d in deliv_rows}))
        with self.pool.connect("case_scopes") as conn:
            peer_scopes = {
                r["scope_id"]: CaseScope(**dict(r))
                for r in conn.execute(
                    "SELECT scope_id, case_id, country, region, audience, platform, channel, "
                    "device, os, language, age_band, eligible, max_spend_usd "
                    f"FROM case_scopes WHERE scope_id IN ({s_ph}) AND case_id IS NULL",
                    s_vals,
                )
            }

        d_ids = [d.delivery_id for d in deliv_rows if d.scope_id in peer_scopes]
        outcomes = self.get_outcome_reports(d_ids, cutoff)
        secondaries = self.get_secondary_reports(d_ids, cutoff)
        vsegs = self.get_video_segment_metrics(d_ids, cutoff)

        out_by_d: dict[str, list[OutcomeReport]] = {}
        for o in outcomes:
            out_by_d.setdefault(o.delivery_id, []).append(o)
        sec_by_d: dict[str, list[SecondaryReport]] = {}
        for s in secondaries:
            sec_by_d.setdefault(s.delivery_id, []).append(s)

        benchmarks: list[PeerBenchmark] = []
        for d in deliv_rows:
            sc = peer_scopes.get(d.scope_id)
            if sc is None:
                continue
            benchmarks.append(
                PeerBenchmark(
                    scope=sc,
                    ad=peer_ads[d.ad_id],
                    delivery=d,
                    outcome_reports=out_by_d.get(d.delivery_id, []),
                    secondary_reports=sec_by_d.get(d.delivery_id, []),
                    video_segments=vsegs.get(d.delivery_id, []),
                )
            )
        return benchmarks
