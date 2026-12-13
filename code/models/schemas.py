"""Pydantic models representing requests, SQLite records, metrics, and output.csv."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class MetricStatus(str, Enum):
    """Published status values for primary and secondary metrics."""

    CONFIRMED = "confirmed"
    PENDING = "pending"
    UNAVAILABLE = "unavailable"
    PARTIAL_WINDOW = "partial_window"
    PROJECTED = "projected"


class ObjectiveType(str, Enum):
    """Supported optimization objectives in marketing_requests.csv."""

    COST_PER_OUTCOME = "cost_per_outcome"
    NET_VALUE = "net_value"
    MAX_CONFIRMED_OUTCOMES = "max_confirmed_outcomes"


class SecondaryOperator(str, Enum):
    """Supported constraint operators for secondary metrics."""

    LTE = "<="
    GTE = ">="


class MarketingRequest(BaseModel):
    """One row from marketing_requests.csv or sample_marketing_requests.csv."""

    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: ObjectiveType
    success_event: str
    outcome_value_usd: float | None = None
    incentive_cost_usd: float | None = None
    secondary_metric: str
    secondary_operator: SecondaryOperator
    secondary_limit_pct: float


class CampaignBrief(BaseModel):
    """Parsed campaign brief markdown metadata."""

    campaign_id: str
    title: str
    file_name: str
    about: str
    primary_metric_text: str
    qualifying_outcome_text: str
    total_budget_text: str
    testing_allowance_text: str
    decision_deadline_text: str
    raw_markdown: str


class CaseScope(BaseModel):
    """Row from case_scopes.sqlite."""

    scope_id: str
    case_id: str | None = None
    country: str
    region: str | None = None
    audience: str
    platform: str
    channel: str
    device: str | None = None
    os: str | None = None
    language: str | None = None
    age_band: str | None = None
    eligible: int | None = None
    max_spend_usd: float | None = None


class AdCreative(BaseModel):
    """Row from ads.sqlite with parsed carousel/video media paths."""

    ad_id: str
    campaign_id: str
    ad_copy: str | None = None
    cta: str | None = None
    media_path: str = ""
    media_files: list[str] = Field(default_factory=list)
    media_type: str = "text_only"  # text_only | image | carousel | video
    existing_media_files: list[str] = Field(default_factory=list)
    missing_media_files: list[str] = Field(default_factory=list)
    ad_source: str
    brand: str


class DeliveryRecord(BaseModel):
    """Row from delivery_report.sqlite."""

    delivery_id: str
    scope_id: str
    delivery_date: str
    impressions: int
    clicks: int
    interactions: int | None = None
    video_starts: int | None = None
    spend_usd: float
    ad_id: str


class OutcomeReport(BaseModel):
    """Row from outcome_reports.sqlite."""

    report_id: str
    delivery_id: str
    event: str
    stage: str
    count: int | None = None
    reported_on: str
    settles_on: str | None = None
    measurement_definition: str | None = None


class SecondaryReport(BaseModel):
    """Row from secondary_reports.sqlite."""

    report_id: str
    delivery_id: str
    metric: str
    numerator: int | None = None
    denominator: int | None = None
    window_days: int
    reported_on: str
    settles_on: str | None = None


class AdLimit(BaseModel):
    """Row from ad_limits.sqlite."""

    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: float | None = None
    remaining_capacity: int | None = None
    effective_on: str
    reported_on: str
    reason: str


class AbTestArmDelivery(BaseModel):
    """Row from ab_tests.sqlite joined with delivery/scope context."""

    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: str
    ad_id: str | None = None
    scope_id: str | None = None


class AbTestComparison(BaseModel):
    """Grouped A/B comparison with arms, deliveries, and pooling assessment."""

    comparison_id: str
    reported_on: str
    changed_element: str
    held_fixed: str
    arms: dict[str, list[AbTestArmDelivery]]
    has_multi_delivery_arm: bool = False
    is_poolable: bool = True
    pooling_note: str | None = None


class VideoSegmentMetric(BaseModel):
    """Row from video_segment_metrics.sqlite with derived engagement rates."""

    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int | None = None
    reported_on: str
    timestamp_label: str = ""
    retention_pct: float | None = None
    cta_clicks_per_100_starts: float | None = None


class PrimaryMetricResult(BaseModel):
    """Primary metric calculation result matching output_json.md."""

    name: str
    value: float | int | None
    unit: str
    status: MetricStatus


class SecondaryMetricResult(BaseModel):
    """Secondary metric calculation & limit check matching output_json.md."""

    name: str
    value: float | None
    unit: str
    status: MetricStatus
    operator: str
    limit: float
    meets_limit: bool | None
    numerator: int | None = None
    denominator: int | None = None
    settles_on: str | None = None
    settles_before_deadline: bool | None = None


class DeliveryPerformance(BaseModel):
    """Computed metrics for a single historical delivery as of request.as_of."""

    delivery: DeliveryRecord
    ad: AdCreative
    scope: CaseScope
    outcome_report: OutcomeReport | None = None
    funnel_reports: list[OutcomeReport] = Field(default_factory=list)
    secondary_report: SecondaryReport | None = None
    active_ad_limit: AdLimit | None = None
    qualifying_outcomes: int | None = None
    primary: PrimaryMetricResult
    secondary: SecondaryMetricResult
    effective_max_spend_usd: float | None = None
    remaining_capacity: int | None = None
    is_fundable: bool = False
    exclusion_reasons: list[str] = Field(default_factory=list)
    projected_outcomes_at_cap: int | None = None
    projected_net_value_at_cap: float | None = None
    net_value_per_spend_usd: float | None = None


class CandidateEvaluation(BaseModel):
    """Aggregated or selected candidate view for a (scope_id, ad_id) pair."""

    scope_id: str
    ad_id: str
    eligible_scope: bool
    delivery_ids: list[str]
    spend_usd: float
    qualifying_outcomes: int | None
    primary: PrimaryMetricResult
    secondary: SecondaryMetricResult
    effective_max_spend_usd: float | None = None
    remaining_capacity: int | None = None
    is_fundable: bool = False
    exclusion_reasons: list[str] = Field(default_factory=list)
    active_limit_id: str | None = None
    outcome_report_ids: list[str] = Field(default_factory=list)
    secondary_report_ids: list[str] = Field(default_factory=list)


class PeerBenchmark(BaseModel):
    """Cutoff-filtered peer delivery and its creative/reports."""

    scope: CaseScope
    ad: AdCreative
    delivery: DeliveryRecord
    outcome_reports: list[OutcomeReport] = Field(default_factory=list)
    secondary_reports: list[SecondaryReport] = Field(default_factory=list)
    video_segments: list[VideoSegmentMetric] = Field(default_factory=list)


class CaseEvidenceBundle(BaseModel):
    """Complete deterministic, cutoff-enforced evidence bundle for one case_id."""

    request: MarketingRequest
    brief: CampaignBrief
    scopes: list[CaseScope]
    deliveries: list[DeliveryRecord]
    ads: dict[str, AdCreative]
    outcome_reports_by_delivery: dict[str, list[OutcomeReport]]
    secondary_reports_by_delivery: dict[str, list[SecondaryReport]]
    active_ad_limits: dict[tuple[str, str], AdLimit]
    ab_tests: list[AbTestComparison]
    video_segments_by_delivery: dict[str, list[VideoSegmentMetric]]
    peer_benchmarks: list[PeerBenchmark]
    evaluations: list[DeliveryPerformance]
    candidates: list[CandidateEvaluation]


# --- Output contract models (output.csv) ---


class ScopeRef(BaseModel):
    """Explicit scope reference object serializing as {'scope_id': '...'} without additionalProperties."""

    scope_id: str

    def __getitem__(self, key: str) -> str:
        if key == "scope_id":
            return self.scope_id
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        return self.scope_id if key == "scope_id" else default


class AllocationItem(BaseModel):
    """Single item in allocations_json."""

    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float | int


class DecisionMetricItem(BaseModel):
    """Single item in decision_metrics_json."""

    ad_variant_id: str
    scope: ScopeRef
    spend_usd: float | None = None
    qualifying_outcomes: int | None = None
    primary: PrimaryMetricResult
    secondary: SecondaryMetricResult


class CreativeRecommendationItem(BaseModel):
    """Single item in creative_recommendations_json."""

    ad_variant_id: str | None
    element: str
    proposed_change: str
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None


class ComparisonItem(BaseModel):
    """Single item in comparisons_json (analyzed or proposed)."""

    status: str  # analyzed | proposed
    comparison_id: str | None = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: float | None = None
    available_for_test_usd: float | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None


class EvidenceRefItem(BaseModel):
    """Single item in evidence_refs_json."""

    source_id: str
    detail: str


class CampaignPlanOutput(BaseModel):
    """Full structured output matching one row of output.csv."""

    case_id: str
    allocations_json: list[AllocationItem]
    unallocated_budget_usd: float | int
    decision_metrics_json: list[DecisionMetricItem]
    creative_recommendations_json: list[CreativeRecommendationItem]
    comparisons_json: list[ComparisonItem]
    evidence_refs_json: list[EvidenceRefItem]
    rationale: str

    def to_csv_row(self) -> dict[str, Any]:
        """Serialize to compact single-line JSON fields for output.csv."""
        import json

        def _dump(items: list[BaseModel]) -> str:
            payload = [item.model_dump(exclude_none=True) for item in items]
            return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

        # Ensure comparison_id: null is preserved when status == "proposed"
        comp_payload = []
        for c in self.comparisons_json:
            d = c.model_dump(exclude_none=True)
            if "comparison_id" not in d:
                d["comparison_id"] = None
            comp_payload.append(d)

        # Ensure ad_variant_id: null is preserved on creative recommendations if None
        cr_payload = []
        for cr in self.creative_recommendations_json:
            d = cr.model_dump(exclude_none=True)
            if "ad_variant_id" not in d:
                d["ad_variant_id"] = None
            cr_payload.append(d)

        # Ensure primary.value / secondary.value / secondary.meets_limit keep null
        # and exclude internal deadline-helper fields from serialized output.csv JSON
        dm_payload = []
        for dm in self.decision_metrics_json:
            d = dm.model_dump(exclude_none=True)
            d["primary"] = dm.primary.model_dump()
            sec_d = dm.secondary.model_dump(
                exclude_none=True,
                exclude={"settles_on", "settles_before_deadline"},
            )
            for req_null_key in ("value", "meets_limit"):
                if req_null_key not in sec_d:
                    sec_d[req_null_key] = None
            d["secondary"] = sec_d
            dm_payload.append(d)

        return {
            "case_id": self.case_id,
            "allocations_json": _dump(self.allocations_json),
            "unallocated_budget_usd": self.unallocated_budget_usd,
            "decision_metrics_json": json.dumps(
                dm_payload, ensure_ascii=False, separators=(",", ":")
            ),
            "creative_recommendations_json": json.dumps(
                cr_payload, ensure_ascii=False, separators=(",", ":")
            ),
            "comparisons_json": json.dumps(
                comp_payload, ensure_ascii=False, separators=(",", ":")
            ),
            "evidence_refs_json": _dump(self.evidence_refs_json),
            "rationale": self.rationale,
        }


# --- Gemini-compatible simplified model-facing output structure ---


class ModelAllocation(BaseModel):
    """Flat allocation entry for Gemini structured output."""

    ad_variant_id: str
    scope_id: str
    allocation_usd: float


class ModelScopeAdPair(BaseModel):
    """Identifies one (ad_variant_id, scope_id) pair evaluated in the decision."""

    ad_variant_id: str
    scope_id: str


class ModelCreativeRecommendation(BaseModel):
    """Gemini-compatible creative recommendation entry."""

    ad_variant_id: str | None = None
    element: str
    proposed_change: str
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None


class ModelComparison(BaseModel):
    """Gemini-compatible comparison entry."""

    status: str
    comparison_id: str | None = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: float | None = None
    available_for_test_usd: float | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None


class ModelDecisionResponse(BaseModel):
    """Simplified Gemini-compatible response converted deterministically to CampaignPlanOutput."""

    case_id: str
    allocations: list[ModelAllocation] = Field(default_factory=list)
    unallocated_budget_usd: float
    evaluated_pairs: list[ModelScopeAdPair] = Field(default_factory=list)
    creative_recommendations: list[ModelCreativeRecommendation] = Field(default_factory=list)
    comparisons: list[ModelComparison] = Field(default_factory=list)
    evidence_refs: list[EvidenceRefItem] = Field(default_factory=list)
    rationale: str

    def to_campaign_plan(self, bundle: CaseEvidenceBundle) -> CampaignPlanOutput:
        """Convert simplified model decision into full validated CampaignPlanOutput."""
        cand_map = {(c.ad_id, c.scope_id): c for c in bundle.candidates}

        alloc_items: list[AllocationItem] = []
        for a in self.allocations:
            amt_num = round(float(a.allocation_usd), 2)
            amt: int | float = int(amt_num) if amt_num.is_integer() else amt_num
            alloc_items.append(
                AllocationItem(
                    ad_variant_id=a.ad_variant_id,
                    scope=ScopeRef(scope_id=a.scope_id),
                    allocation_usd=amt,
                )
            )

        unalloc_num = round(float(self.unallocated_budget_usd), 2)
        unalloc: int | float = int(unalloc_num) if unalloc_num.is_integer() else unalloc_num

        # Hydrate exact primary/secondary metric objects from Phase 1 deterministic bundle
        pairs_to_emit: list[tuple[str, str]] = []
        seen_pairs: set[tuple[str, str]] = set()
        for p in self.evaluated_pairs:
            key = (p.ad_variant_id, p.scope_id)
            if key in cand_map and key not in seen_pairs:
                seen_pairs.add(key)
                pairs_to_emit.append(key)
        if not pairs_to_emit:
            for c in bundle.candidates:
                key = (c.ad_id, c.scope_id)
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    pairs_to_emit.append(key)

        dm_items: list[DecisionMetricItem] = []
        for ad_id, scope_id in pairs_to_emit:
            c = cand_map[(ad_id, scope_id)]
            dm_items.append(
                DecisionMetricItem(
                    ad_variant_id=c.ad_id,
                    scope=ScopeRef(scope_id=c.scope_id),
                    spend_usd=c.spend_usd,
                    qualifying_outcomes=c.qualifying_outcomes,
                    primary=c.primary,
                    secondary=c.secondary,
                )
            )

        cr_items = [
            CreativeRecommendationItem(**cr.model_dump())
            for cr in self.creative_recommendations
        ]
        comp_items = [ComparisonItem(**comp.model_dump()) for comp in self.comparisons]

        return CampaignPlanOutput(
            case_id=self.case_id,
            allocations_json=alloc_items,
            unallocated_budget_usd=unalloc,
            decision_metrics_json=dm_items,
            creative_recommendations_json=cr_items,
            comparisons_json=comp_items,
            evidence_refs_json=self.evidence_refs,
            rationale=self.rationale,
        )
