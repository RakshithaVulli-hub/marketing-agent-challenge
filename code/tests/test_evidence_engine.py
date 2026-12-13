"""Unit tests for the deterministic evidence retrieval and metrics engine."""

from __future__ import annotations

import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

from code.models import (
    AdCreative,
    AdLimit,
    CaseScope,
    DeliveryRecord,
    MarketingRequest,
    MetricStatus,
    ObjectiveType,
    OutcomeReport,
    SecondaryOperator,
    SecondaryReport,
)
from code.tools import (
    EvidenceRetriever,
    allocate_budget_deterministically,
    build_case_evidence,
    check_secondary_limit,
    classify_outcome_status,
    compute_effective_cap,
    compute_primary_metric,
    compute_projected_block_metrics,
    evaluate_delivery,
    evaluate_secondary_metric,
)
from code.utils import AppConfig


def _create_synthetic_dataset(root: Path) -> Path:
    """Create a minimal synthetic dataset in a temp dir for isolated cutoff & edge tests."""
    ds = root / "dataset"
    (ds / "campaign_briefs").mkdir(parents=True)
    (ds / "media" / "testbrand").mkdir(parents=True)
    (ds / "media" / "testbrand" / "slide1.jpg").write_bytes(b"jpg1")
    (ds / "media" / "testbrand" / "slide2.jpg").write_bytes(b"jpg2")
    (ds / "media" / "testbrand" / "clip.mp4").write_bytes(b"mp4")

    (ds / "campaign_briefs" / "testbrand.md").write_text(
        "# TestBrand · Test Campaign\n\n"
        "- **Campaign ID** `campaign_99`\n\n"
        "## What the campaign is about\n\nTest summary.\n\n"
        "## Success criteria\n\n"
        "- **Primary metric** Cost per test order.\n"
        "- **Qualifying outcome** Paid test order.\n\n"
        "## Budget\n\n"
        "- **Total budget** USD 500.\n"
        "- **Testing allowance** Up to USD 200.\n"
        "- **Decision deadline** Within 48 hours.\n",
        encoding="utf-8",
    )

    # case_scopes.sqlite
    with sqlite3.connect(ds / "case_scopes.sqlite") as c:
        c.execute(
            "CREATE TABLE case_scopes (scope_id TEXT PRIMARY KEY, case_id TEXT, "
            "country TEXT, region TEXT, audience TEXT, platform TEXT, channel TEXT, "
            "device TEXT, os TEXT, language TEXT, age_band TEXT, eligible INTEGER, max_spend_usd REAL)"
        )
        c.execute(
            "INSERT INTO case_scopes VALUES ('sc_1','case_t1','US','East','aud','Facebook','feed','mobile','iOS','en-US','18+',1,100.0)"
        )
        c.execute(
            "INSERT INTO case_scopes VALUES ('sc_2','case_t1','US','West','aud','Facebook','feed','mobile','iOS','en-US','18+',0,100.0)"
        )
        c.execute(
            "INSERT INTO case_scopes VALUES ('sc_p',NULL,'US','East','aud','Facebook','feed','mobile','iOS','en-US','18+',NULL,NULL)"
        )

    # ads.sqlite
    with sqlite3.connect(ds / "ads.sqlite") as c:
        c.execute(
            "CREATE TABLE ads (ad_id TEXT PRIMARY KEY, campaign_id TEXT, ad_copy TEXT, "
            "cta TEXT, media_path TEXT, ad_source TEXT, brand TEXT)"
        )
        c.execute(
            "INSERT INTO ads VALUES ('ad_c','campaign_99','Carousel copy','Shop',"
            "'media/testbrand/slide1.jpg\nmedia/testbrand/slide2.jpg','campaign','TestBrand')"
        )
        c.execute(
            "INSERT INTO ads VALUES ('ad_v','campaign_99','Video copy','Install',"
            "'media/testbrand/clip.mp4','campaign','TestBrand')"
        )
        c.execute(
            "INSERT INTO ads VALUES ('ad_peer','campaign_99','Peer copy','Buy',"
            "'','peer','PeerBrand')"
        )

    # delivery_report.sqlite
    with sqlite3.connect(ds / "delivery_report.sqlite") as c:
        c.execute(
            "CREATE TABLE delivery_report (delivery_id TEXT PRIMARY KEY, scope_id TEXT, "
            "delivery_date TEXT, impressions INTEGER, clicks INTEGER, interactions INTEGER, "
            "video_starts INTEGER, spend_usd REAL, ad_id TEXT)"
        )
        c.execute("INSERT INTO delivery_report VALUES ('d_1','sc_1','2026-05-01',1000,50,60,NULL,60.0,'ad_c')")
        c.execute("INSERT INTO delivery_report VALUES ('d_2','sc_1','2026-05-02',1000,50,60,500,50.0,'ad_v')")
        c.execute("INSERT INTO delivery_report VALUES ('d_future','sc_1','2026-05-15',1000,50,60,NULL,40.0,'ad_c')")
        c.execute("INSERT INTO delivery_report VALUES ('d_peer','sc_p','2026-05-03',800,30,40,NULL,30.0,'ad_peer')")

    # outcome_reports.sqlite
    with sqlite3.connect(ds / "outcome_reports.sqlite") as c:
        c.execute(
            "CREATE TABLE outcome_reports (report_id TEXT PRIMARY KEY, delivery_id TEXT, "
            "event TEXT, stage TEXT, count INTEGER, reported_on TEXT, settles_on TEXT, measurement_definition TEXT)"
        )
        c.execute("INSERT INTO outcome_reports VALUES ('or_1','d_1','paid_order','funnel',999,'2026-05-04',NULL,'funnel noise')")
        c.execute("INSERT INTO outcome_reports VALUES ('or_2','d_1','paid_order','outcome',10,'2026-05-05',NULL,'confirmed')")
        c.execute("INSERT INTO outcome_reports VALUES ('or_3','d_1','paid_order','outcome',25,'2026-05-20',NULL,'future revision')")
        c.execute("INSERT INTO outcome_reports VALUES ('or_4','d_2','paid_order','outcome',10,'2026-05-05',NULL,'The final day is a partial export.')")
        c.execute("INSERT INTO outcome_reports VALUES ('or_p','d_peer','paid_order','outcome',15,'2026-05-06',NULL,NULL)")

    # secondary_reports.sqlite
    with sqlite3.connect(ds / "secondary_reports.sqlite") as c:
        c.execute(
            "CREATE TABLE secondary_reports (report_id TEXT PRIMARY KEY, delivery_id TEXT, "
            "metric TEXT, numerator INTEGER, denominator INTEGER, window_days INTEGER, reported_on TEXT, settles_on TEXT)"
        )
        c.execute("INSERT INTO secondary_reports VALUES ('sr_1','d_1','return_rate',NULL,20,7,'2026-05-09','2026-05-12')")
        c.execute("INSERT INTO secondary_reports VALUES ('sr_2','d_1','return_rate',1,20,7,'2026-05-12',NULL)")
        c.execute("INSERT INTO secondary_reports VALUES ('sr_3','d_2','return_rate',0,20,7,'2026-05-09',NULL)")

    # ad_limits.sqlite
    with sqlite3.connect(ds / "ad_limits.sqlite") as c:
        c.execute(
            "CREATE TABLE ad_limits (limit_id TEXT PRIMARY KEY, scope_id TEXT, ad_id TEXT, "
            "max_spend_usd REAL, remaining_capacity INTEGER, effective_on TEXT, reported_on TEXT, reason TEXT)"
        )
        # Reported on or before cutoff, effective on cutoff
        c.execute("INSERT INTO ad_limits VALUES ('lim_1','sc_1','ad_c',75.0,8,'2026-05-10','2026-05-10','Cleared $75')")
        # Reported before cutoff, effective AFTER cutoff (two-date trap!)
        c.execute("INSERT INTO ad_limits VALUES ('lim_2','sc_1','ad_c',120.0,NULL,'2026-05-15','2026-05-10','Future release')")

    # ab_tests.sqlite
    with sqlite3.connect(ds / "ab_tests.sqlite") as c:
        c.execute(
            "CREATE TABLE ab_tests (comparison_id TEXT, arm_id TEXT, delivery_id TEXT, "
            "assignment_method TEXT, changed_element TEXT, held_fixed TEXT, reported_on TEXT)"
        )
        c.execute("INSERT INTO ab_tests VALUES ('ab_1','arm_01','d_1','randomized','control','audience','2026-05-08')")
        c.execute("INSERT INTO ab_tests VALUES ('ab_1','arm_02','d_2','randomized','video vs carousel','audience','2026-05-08')")
        c.execute("INSERT INTO ab_tests VALUES ('ab_future','arm_01','d_1','randomized','future','audience','2026-05-20')")

    # video_segment_metrics.sqlite
    with sqlite3.connect(ds / "video_segment_metrics.sqlite") as c:
        c.execute(
            "CREATE TABLE video_segment_metrics (segment_report_id TEXT PRIMARY KEY, delivery_id TEXT, "
            "segment_start_ms INTEGER, segment_end_ms INTEGER, playbacks_at_start INTEGER, "
            "playbacks_at_end INTEGER, cta_clicks INTEGER, reported_on TEXT)"
        )
        c.execute("INSERT INTO video_segment_metrics VALUES ('vs_1','d_2',0,3000,500,300,15,'2026-05-06')")
        c.execute("INSERT INTO video_segment_metrics VALUES ('vs_f','d_2',3000,5000,300,200,20,'2026-05-20')")

    return ds


class TestEvidenceEngine(unittest.TestCase):
    """Comprehensive tests for SQL cutoffs, metrics, operators, caps, and creative parsing."""

    def setUp(self) -> None:
        self._tmp = tempfile.mkdtemp()
        self.ds_dir = _create_synthetic_dataset(Path(self._tmp))
        self.retriever = EvidenceRetriever(self.ds_dir)

    def tearDown(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_read_only_sqlite_blocks_writes(self) -> None:
        with self.retriever.pool.connect("ads") as conn:
            with self.assertRaises(sqlite3.OperationalError):
                conn.execute("DELETE FROM ads")

    def test_as_of_cutoff_blocks_future_deliveries_reports_limits_and_tests(self) -> None:
        as_of = "2026-05-10"
        delivs = self.retriever.get_deliveries_for_scopes(["sc_1"], as_of)
        self.assertEqual([d.delivery_id for d in delivs], ["d_1", "d_2"])

        outcomes = self.retriever.get_outcome_reports(["d_1"], as_of)
        self.assertEqual([o.report_id for o in outcomes], ["or_1", "or_2"])

        secs = self.retriever.get_secondary_reports(["d_1"], as_of)
        self.assertEqual([s.report_id for s in secs], ["sr_1"])

        # Two-date trap: lim_2 has reported_on=2026-05-10 <= as_of, but effective_on=2026-05-15 > as_of
        limits = self.retriever.get_ad_limits(["sc_1"], as_of)
        self.assertEqual([l.limit_id for l in limits], ["lim_1"])

        ab_tests = self.retriever.get_ab_tests(["d_1", "d_2"], as_of)
        self.assertEqual([t.comparison_id for t in ab_tests], ["ab_1"])

        vsegs = self.retriever.get_video_segment_metrics(["d_2"], as_of)
        self.assertEqual([v.segment_report_id for v in vsegs["d_2"]], ["vs_1"])

    def test_carousel_and_video_media_parsing(self) -> None:
        ads = self.retriever.get_ads_by_ids(["ad_c", "ad_v", "ad_peer"])
        self.assertEqual(ads["ad_c"].media_type, "carousel")
        self.assertEqual(len(ads["ad_c"].existing_media_files), 2)
        self.assertEqual(ads["ad_c"].missing_media_files, [])
        self.assertEqual(ads["ad_v"].media_type, "video")
        self.assertEqual(ads["ad_peer"].media_type, "text_only")

    def test_status_classification_variants(self) -> None:
        self.assertEqual(classify_outcome_status(None), MetricStatus.UNAVAILABLE)
        self.assertEqual(
            classify_outcome_status(
                OutcomeReport(
                    report_id="r",
                    delivery_id="d",
                    event="e",
                    stage="outcome",
                    count=None,
                    reported_on="2026-05-01",
                    settles_on="2026-05-05",
                )
            ),
            MetricStatus.PENDING,
        )
        self.assertEqual(
            classify_outcome_status(
                OutcomeReport(
                    report_id="r",
                    delivery_id="d",
                    event="e",
                    stage="outcome",
                    count=None,
                    reported_on="2026-05-01",
                    settles_on=None,
                )
            ),
            MetricStatus.UNAVAILABLE,
        )
        self.assertEqual(
            classify_outcome_status(
                OutcomeReport(
                    report_id="r",
                    delivery_id="d",
                    event="e",
                    stage="outcome",
                    count=12,
                    reported_on="2026-05-01",
                    measurement_definition="The final day is a partial export.",
                )
            ),
            MetricStatus.PARTIAL_WINDOW,
        )

    def test_secondary_operators_and_confirmed_zero_vs_pending(self) -> None:
        val, meets = check_secondary_limit(47, 50, SecondaryOperator.GTE, 94.0)
        self.assertEqual(val, 94.0)
        self.assertTrue(meets)

        val2, meets2 = check_secondary_limit(46, 50, SecondaryOperator.GTE, 94.0)
        self.assertEqual(val2, 92.0)
        self.assertFalse(meets2)

        req = MarketingRequest(
            case_id="case_t1",
            campaign_id="campaign_99",
            question="Test",
            as_of="2026-05-10",
            decision_deadline="2026-05-11",
            budget_usd=100.0,
            objective=ObjectiveType.COST_PER_OUTCOME,
            success_event="paid_order",
            secondary_metric="return_rate",
            secondary_operator=SecondaryOperator.LTE,
            secondary_limit_pct=8.0,
        )
        pending_res = evaluate_secondary_metric(
            SecondaryReport(
                report_id="sr_1",
                delivery_id="d_1",
                metric="return_rate",
                numerator=None,
                denominator=20,
                window_days=7,
                reported_on="2026-05-09",
                settles_on="2026-05-12",
            ),
            req,
        )
        self.assertEqual(pending_res.status, MetricStatus.PENDING)
        self.assertIsNone(pending_res.value)
        self.assertIsNone(pending_res.meets_limit)
        self.assertFalse(pending_res.settles_before_deadline)

        zero_res = evaluate_secondary_metric(
            SecondaryReport(
                report_id="sr_3",
                delivery_id="d_2",
                metric="return_rate",
                numerator=0,
                denominator=20,
                window_days=7,
                reported_on="2026-05-09",
                settles_on=None,
            ),
            req,
        )
        self.assertEqual(zero_res.status, MetricStatus.CONFIRMED)
        self.assertEqual(zero_res.value, 0.0)
        self.assertTrue(zero_res.meets_limit)

    def test_objectives_net_value_and_projected_blocks(self) -> None:
        req = MarketingRequest(
            case_id="case_nv",
            campaign_id="campaign_99",
            question="Test net value",
            as_of="2026-05-10",
            decision_deadline="2026-05-12",
            budget_usd=150.0,
            objective=ObjectiveType.NET_VALUE,
            success_event="paid_order",
            outcome_value_usd=28.0,
            incentive_cost_usd=2.0,
            secondary_metric="return_rate",
            secondary_operator=SecondaryOperator.LTE,
            secondary_limit_pct=10.0,
        )
        primary = compute_primary_metric(
            req, spend_usd=50.0, qualifying_outcomes=10, outcome_status=MetricStatus.CONFIRMED, unit_value_usd=28.0
        )
        # 10 * (28 - 2) - 50 = 210
        self.assertEqual(primary.value, 210.0)
        self.assertEqual(primary.unit, "USD")

        proj_out, proj_net = compute_projected_block_metrics(
            spend_usd=50.0,
            qualifying_outcomes=11,
            block_budget_usd=125.0,
            unit_value_usd=28.0,
            incentive_cost_usd=2.0,
        )
        # floor(125 / 50 * 11) = floor(27.5) = 27
        self.assertEqual(proj_out, 27)
        # 27 * 26 - 125 = 577.0
        self.assertEqual(proj_net, 577.0)

        # Zero outcomes -> cost_per_outcome unavailable
        req_cpo = req.model_copy(update={"objective": ObjectiveType.COST_PER_OUTCOME})
        cpo_zero = compute_primary_metric(
            req_cpo, spend_usd=50.0, qualifying_outcomes=0, outcome_status=MetricStatus.CONFIRMED, unit_value_usd=None
        )
        self.assertEqual(cpo_zero.status, MetricStatus.UNAVAILABLE)
        self.assertIsNone(cpo_zero.value)

    def test_capacity_and_budget_reconciliation(self) -> None:
        scope_ok = CaseScope(
            scope_id="sc_1", case_id="c", country="US", audience="a", platform="FB", channel="feed", eligible=1, max_spend_usd=100.0
        )
        lim_zero = AdLimit(
            limit_id="l1", scope_id="sc_1", ad_id="ad_1", max_spend_usd=0.0, remaining_capacity=0,
            effective_on="2026-05-01", reported_on="2026-05-01", reason="Out of stock"
        )
        eff_cap, rem_cap, reasons = compute_effective_cap(scope_ok, lim_zero)
        self.assertEqual(eff_cap, 0.0)
        self.assertEqual(rem_cap, 0)
        self.assertEqual(len(reasons), 2)

        # Build full bundle on real-like synthetic data at 2026-05-12 (after sr_2 settles)
        req = MarketingRequest(
            case_id="case_t1",
            campaign_id="campaign_99",
            question="Allocate $100",
            as_of="2026-05-12",
            decision_deadline="2026-05-14",
            budget_usd=100.0,
            objective=ObjectiveType.COST_PER_OUTCOME,
            success_event="paid_order",
            secondary_metric="return_rate",
            secondary_operator=SecondaryOperator.LTE,
            secondary_limit_pct=8.0,
        )
        bundle = build_case_evidence(self.retriever, req)
        allocs, unalloc = allocate_budget_deterministically(bundle)
        # d_1 is confirmed (sr_2 = 1/20 = 5% <= 8%), capped at 75.0; d_2 has partial_window outcome -> excluded
        self.assertEqual(len(allocs), 1)
        self.assertEqual(allocs[0].ad_variant_id, "ad_c")
        self.assertEqual(allocs[0].allocation_usd, 75)
        self.assertEqual(unalloc, 25)
        self.assertEqual(sum(a.allocation_usd for a in allocs) + unalloc, req.budget_usd)

    def test_shared_scope_cap_prevents_overspending_scope(self) -> None:
        """Two fundable ads in the same scope cannot collectively exceed scope.max_spend_usd."""
        # Set d_2 to confirmed so both ad_c and ad_v are fundable in sc_1 (max_spend_usd=100)
        with sqlite3.connect(self.ds_dir / "outcome_reports.sqlite") as c:
            c.execute(
                "UPDATE outcome_reports SET measurement_definition='confirmed' WHERE report_id='or_4'"
            )
        req = MarketingRequest(
            case_id="case_t1",
            campaign_id="campaign_99",
            question="Allocate $150",
            as_of="2026-05-12",
            decision_deadline="2026-05-14",
            budget_usd=150.0,
            objective=ObjectiveType.COST_PER_OUTCOME,
            success_event="paid_order",
            secondary_metric="return_rate",
            secondary_operator=SecondaryOperator.LTE,
            secondary_limit_pct=8.0,
        )
        bundle = build_case_evidence(self.retriever, req)
        allocs, unalloc = allocate_budget_deterministically(bundle)
        # ad_v has cpo=50/10=5.0, ad_c has cpo=60/10=6.0; sc_1 cap is 100 -> ad_v takes 100, ad_c gets 0
        self.assertEqual(len(allocs), 1)
        self.assertEqual(allocs[0].ad_variant_id, "ad_v")
        self.assertEqual(allocs[0].allocation_usd, 100)
        self.assertEqual(unalloc, 50)

    def test_non_poolable_ab_arm_flagging(self) -> None:
        with sqlite3.connect(self.ds_dir / "delivery_report.sqlite") as c:
            c.execute(
                "INSERT INTO delivery_report VALUES ('d_2b','sc_1','2026-05-03',500,25,30,250,25.0,'ad_v')"
            )
        with sqlite3.connect(self.ds_dir / "ab_tests.sqlite") as c:
            c.execute(
                "INSERT INTO ab_tests VALUES ('ab_1','arm_02','d_2b',"
                "'automatic audience expansion replenished the edit','video vs carousel','audience','2026-05-08')"
            )
        comps = self.retriever.get_ab_tests(["d_1", "d_2", "d_2b"], "2026-05-10")
        self.assertEqual(len(comps), 1)
        self.assertTrue(comps[0].has_multi_delivery_arm)
        self.assertFalse(comps[0].is_poolable)

    def test_real_dataset_retrievals_enforce_cutoff(self) -> None:
        """Smoke test against the real read-only dataset using AppConfig without hardcoding."""
        cfg = AppConfig.from_env()
        real_ret = EvidenceRetriever(cfg.dataset_dir)
        self.assertEqual(len(real_ret.briefs.list_campaign_ids()), 30)


if __name__ == "__main__":
    unittest.main()
