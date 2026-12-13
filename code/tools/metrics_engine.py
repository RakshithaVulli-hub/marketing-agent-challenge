"""Deterministic metric calculation, status classification, and objective engine."""

from __future__ import annotations

import math

from code.models import (
    AbTestComparison,
    AdCreative,
    AdLimit,
    AllocationItem,
    CandidateEvaluation,
    CaseEvidenceBundle,
    CaseScope,
    DeliveryPerformance,
    DeliveryRecord,
    MarketingRequest,
    MetricStatus,
    ObjectiveType,
    OutcomeReport,
    PrimaryMetricResult,
    SecondaryMetricResult,
    SecondaryOperator,
    SecondaryReport,
)
from code.utils.dates import is_on_or_before
from code.utils.text_parsers import (
    extract_ad_specific_values,
    extract_contribution_per_outcome,
    requires_complete_block,
)

from .evidence_retriever import EvidenceRetriever


_PARTIAL_MARKERS = (
    "partial export",
    "partial window",
    "incomplete",
    "provisional",
)


def classify_outcome_status(report: OutcomeReport | None) -> MetricStatus:
    """Classify the status of the latest qualifying outcome report as of cutoff."""
    if report is None:
        return MetricStatus.UNAVAILABLE
    if report.count is None:
        if report.settles_on is not None:
            return MetricStatus.PENDING
        return MetricStatus.UNAVAILABLE
    defn = (report.measurement_definition or "").lower()
    if any(marker in defn for marker in _PARTIAL_MARKERS):
        return MetricStatus.PARTIAL_WINDOW
    return MetricStatus.CONFIRMED


def check_secondary_limit(
    numerator: int,
    denominator: int,
    operator: SecondaryOperator,
    limit_pct: float,
) -> tuple[float, bool]:
    """Compute exact percentage rate (rounded to 2 decimals) and operator check."""
    exact_pct = (numerator * 100.0) / denominator
    rounded_pct = round(exact_pct, 2)
    if operator == SecondaryOperator.LTE:
        meets = exact_pct <= limit_pct + 1e-9
    elif operator == SecondaryOperator.GTE:
        meets = exact_pct >= limit_pct - 1e-9
    else:
        raise ValueError(f"Unsupported secondary operator: {operator!r}")
    return rounded_pct, meets


def evaluate_secondary_metric(
    report: SecondaryReport | None,
    request: MarketingRequest,
) -> SecondaryMetricResult:
    """Evaluate a secondary metric report against request operator and limit."""
    if report is None:
        return SecondaryMetricResult(
            name=request.secondary_metric,
            value=None,
            unit="percent",
            status=MetricStatus.UNAVAILABLE,
            operator=request.secondary_operator.value,
            limit=request.secondary_limit_pct,
            meets_limit=None,
        )

    settles_before = (
        is_on_or_before(report.settles_on, request.decision_deadline)
        if report.settles_on and request.decision_deadline
        else None
    )

    if report.denominator is None or report.denominator <= 0:
        return SecondaryMetricResult(
            name=request.secondary_metric,
            value=None,
            unit="percent",
            status=MetricStatus.UNAVAILABLE,
            operator=request.secondary_operator.value,
            limit=request.secondary_limit_pct,
            meets_limit=None,
            numerator=report.numerator,
            denominator=report.denominator,
            settles_on=report.settles_on,
            settles_before_deadline=settles_before,
        )

    if report.numerator is None:
        status = (
            MetricStatus.PENDING
            if report.settles_on is not None
            else MetricStatus.UNAVAILABLE
        )
        return SecondaryMetricResult(
            name=request.secondary_metric,
            value=None,
            unit="percent",
            status=status,
            operator=request.secondary_operator.value,
            limit=request.secondary_limit_pct,
            meets_limit=None,
            numerator=None,
            denominator=report.denominator,
            settles_on=report.settles_on,
            settles_before_deadline=settles_before,
        )

    val, meets = check_secondary_limit(
        report.numerator,
        report.denominator,
        request.secondary_operator,
        request.secondary_limit_pct,
    )
    return SecondaryMetricResult(
        name=request.secondary_metric,
        value=val,
        unit="percent",
        status=MetricStatus.CONFIRMED,
        operator=request.secondary_operator.value,
        limit=request.secondary_limit_pct,
        meets_limit=meets,
        numerator=report.numerator,
        denominator=report.denominator,
        settles_on=report.settles_on,
        settles_before_deadline=settles_before,
    )


def resolve_unit_outcome_value(
    request: MarketingRequest,
    ad_id: str,
    active_limit: AdLimit | None,
) -> float | None:
    """Resolve per-outcome USD value from CSV field, question terms, or limit terms."""
    if request.outcome_value_usd is not None:
        return request.outcome_value_usd
    ad_vals = extract_ad_specific_values(request.question)
    if ad_id in ad_vals:
        return ad_vals[ad_id]
    if active_limit is not None:
        from_reason = extract_contribution_per_outcome(active_limit.reason)
        if from_reason is not None:
            return from_reason
    return None


def compute_primary_metric(
    request: MarketingRequest,
    spend_usd: float,
    qualifying_outcomes: int | None,
    outcome_status: MetricStatus,
    unit_value_usd: float | None,
) -> PrimaryMetricResult:
    """Calculate primary metric value and status for cost_per_outcome, net_value, or max_confirmed_outcomes."""
    obj = request.objective
    if obj == ObjectiveType.COST_PER_OUTCOME:
        if outcome_status in (MetricStatus.PENDING, MetricStatus.UNAVAILABLE) or qualifying_outcomes is None:
            return PrimaryMetricResult(
                name="cost_per_outcome",
                value=None,
                unit="USD",
                status=outcome_status,
            )
        if qualifying_outcomes <= 0:
            return PrimaryMetricResult(
                name="cost_per_outcome",
                value=None,
                unit="USD",
                status=MetricStatus.UNAVAILABLE,
            )
        return PrimaryMetricResult(
            name="cost_per_outcome",
            value=round(spend_usd / qualifying_outcomes, 2),
            unit="USD",
            status=outcome_status,
        )

    if obj == ObjectiveType.NET_VALUE:
        if outcome_status in (MetricStatus.PENDING, MetricStatus.UNAVAILABLE) or qualifying_outcomes is None:
            return PrimaryMetricResult(
                name="net_value",
                value=None,
                unit="USD",
                status=outcome_status,
            )
        if unit_value_usd is None:
            return PrimaryMetricResult(
                name="net_value",
                value=None,
                unit="USD",
                status=MetricStatus.UNAVAILABLE,
            )
        incentive = request.incentive_cost_usd or 0.0
        net = round(qualifying_outcomes * (unit_value_usd - incentive) - spend_usd, 2)
        return PrimaryMetricResult(
            name="net_value",
            value=net,
            unit="USD",
            status=outcome_status,
        )

    if obj == ObjectiveType.MAX_CONFIRMED_OUTCOMES:
        if outcome_status in (MetricStatus.PENDING, MetricStatus.UNAVAILABLE) or qualifying_outcomes is None:
            return PrimaryMetricResult(
                name="max_confirmed_outcomes",
                value=None,
                unit="count",
                status=outcome_status,
            )
        return PrimaryMetricResult(
            name="max_confirmed_outcomes",
            value=qualifying_outcomes,
            unit="count",
            status=outcome_status,
        )

    raise ValueError(f"Unsupported objective: {obj!r}")


def compute_projected_block_metrics(
    spend_usd: float,
    qualifying_outcomes: int,
    block_budget_usd: float,
    unit_value_usd: float | None = None,
    incentive_cost_usd: float = 0.0,
) -> tuple[int | None, float | None]:
    """Project whole qualifying outcomes (floored) and net value for a block reservation."""
    if spend_usd <= 0 or block_budget_usd < 0:
        return None, None
    projected_outcomes = math.floor((block_budget_usd / spend_usd) * qualifying_outcomes)
    projected_net = None
    if unit_value_usd is not None:
        projected_net = round(
            projected_outcomes * (unit_value_usd - incentive_cost_usd) - block_budget_usd,
            2,
        )
    return projected_outcomes, projected_net


def compute_effective_cap(
    scope: CaseScope,
    active_limit: AdLimit | None,
) -> tuple[float | None, int | None, list[str]]:
    """Compute effective USD spend cap and remaining capacity for (scope, ad)."""
    reasons: list[str] = []
    if scope.eligible != 1:
        reasons.append(f"Scope {scope.scope_id} is ineligible (eligible={scope.eligible}).")
        return 0.0, None, reasons

    caps: list[float] = []
    if scope.max_spend_usd is not None:
        caps.append(scope.max_spend_usd)
        if scope.max_spend_usd <= 0:
            reasons.append(f"Scope {scope.scope_id} max_spend_usd is {scope.max_spend_usd}.")

    rem_cap: int | None = None
    if active_limit is not None:
        if active_limit.max_spend_usd is not None:
            caps.append(active_limit.max_spend_usd)
            if active_limit.max_spend_usd <= 0:
                reasons.append(
                    f"Active ad limit {active_limit.limit_id} sets max_spend_usd=0.0 ({active_limit.reason})."
                )
        if active_limit.remaining_capacity is not None:
            rem_cap = active_limit.remaining_capacity
            if rem_cap <= 0:
                reasons.append(
                    f"Active ad limit {active_limit.limit_id} has remaining_capacity=0 ({active_limit.reason})."
                )

    eff_cap = min(caps) if caps else None
    return eff_cap, rem_cap, reasons


def evaluate_delivery(
    delivery: DeliveryRecord,
    ad: AdCreative,
    scope: CaseScope,
    outcomes: list[OutcomeReport],
    secondaries: list[SecondaryReport],
    active_limit: AdLimit | None,
    request: MarketingRequest,
) -> DeliveryPerformance:
    """Compute full deterministic evaluation for one historical delivery."""
    matching_outcomes = [
        o for o in outcomes if o.stage == "outcome" and o.event == request.success_event
    ]
    latest_outcome = matching_outcomes[-1] if matching_outcomes else None
    funnel_reports = [o for o in outcomes if o.stage == "funnel"]

    matching_sec = [s for s in secondaries if s.metric == request.secondary_metric]
    latest_sec = matching_sec[-1] if matching_sec else None

    out_status = classify_outcome_status(latest_outcome)
    qual_count = (
        latest_outcome.count
        if latest_outcome is not None and out_status in (MetricStatus.CONFIRMED, MetricStatus.PARTIAL_WINDOW)
        else None
    )
    unit_val = resolve_unit_outcome_value(request, ad.ad_id, active_limit)
    primary = compute_primary_metric(
        request, delivery.spend_usd, qual_count, out_status, unit_val
    )
    secondary = evaluate_secondary_metric(latest_sec, request)

    eff_cap, rem_cap, cap_reasons = compute_effective_cap(scope, active_limit)
    reasons = list(cap_reasons)

    if ad.ad_source != "campaign":
        reasons.append(f"Ad {ad.ad_id} is a peer ad (ad_source={ad.ad_source!r}) and cannot be funded.")
    if primary.status != MetricStatus.CONFIRMED or primary.value is None:
        reasons.append(f"Primary metric status is {primary.status.value}.")
    if secondary.status != MetricStatus.CONFIRMED:
        msg = f"Secondary metric status is {secondary.status.value}"
        if secondary.settles_on:
            msg += f" (settles_on={secondary.settles_on}, deadline={request.decision_deadline})"
        reasons.append(msg + ".")
    elif secondary.meets_limit is False:
        reasons.append(
            f"Secondary metric {secondary.value}% fails {secondary.operator} {secondary.limit}%."
        )

    projected_outcomes = None
    projected_net = None
    net_per_spend = None
    if (
        qual_count is not None
        and delivery.spend_usd > 0
        and eff_cap is not None
        and eff_cap > 0
    ):
        projected_outcomes, projected_net = compute_projected_block_metrics(
            delivery.spend_usd,
            qual_count,
            eff_cap,
            unit_value_usd=unit_val,
            incentive_cost_usd=request.incentive_cost_usd or 0.0,
        )
    if (
        request.objective == ObjectiveType.NET_VALUE
        and primary.status == MetricStatus.CONFIRMED
        and isinstance(primary.value, (int, float))
        and delivery.spend_usd > 0
    ):
        net_per_spend = round(float(primary.value) / delivery.spend_usd, 4)

    is_fundable = len(reasons) == 0

    return DeliveryPerformance(
        delivery=delivery,
        ad=ad,
        scope=scope,
        outcome_report=latest_outcome,
        funnel_reports=funnel_reports,
        secondary_report=latest_sec,
        active_ad_limit=active_limit,
        qualifying_outcomes=qual_count,
        primary=primary,
        secondary=secondary,
        effective_max_spend_usd=eff_cap,
        remaining_capacity=rem_cap,
        is_fundable=is_fundable,
        exclusion_reasons=reasons,
        projected_outcomes_at_cap=projected_outcomes,
        projected_net_value_at_cap=projected_net,
        net_value_per_spend_usd=net_per_spend,
    )


def build_candidate_evaluations(
    evaluations: list[DeliveryPerformance],
    ab_tests: list[AbTestComparison],
    request: MarketingRequest,
) -> list[CandidateEvaluation]:
    """Group delivery evaluations into (scope_id, ad_id) candidates, honoring A/B pooling safety."""
    non_poolable_delivs: set[str] = set()
    for comp in ab_tests:
        if comp.has_multi_delivery_arm and not comp.is_poolable:
            for arm_rows in comp.arms.values():
                for r in arm_rows:
                    non_poolable_delivs.add(r.delivery_id)

    grouped: dict[tuple[str, str], list[DeliveryPerformance]] = {}
    for ev in evaluations:
        grouped.setdefault((ev.scope.scope_id, ev.ad.ad_id), []).append(ev)

    candidates: list[CandidateEvaluation] = []
    for (scope_id, ad_id), group in sorted(grouped.items()):
        if len(group) == 1:
            ev = group[0]
            candidates.append(
                CandidateEvaluation(
                    scope_id=scope_id,
                    ad_id=ad_id,
                    eligible_scope=(ev.scope.eligible == 1),
                    delivery_ids=[ev.delivery.delivery_id],
                    spend_usd=ev.delivery.spend_usd,
                    qualifying_outcomes=ev.qualifying_outcomes,
                    primary=ev.primary,
                    secondary=ev.secondary,
                    effective_max_spend_usd=ev.effective_max_spend_usd,
                    remaining_capacity=ev.remaining_capacity,
                    is_fundable=ev.is_fundable,
                    exclusion_reasons=ev.exclusion_reasons,
                    active_limit_id=(
                        ev.active_ad_limit.limit_id if ev.active_ad_limit else None
                    ),
                    outcome_report_ids=(
                        [ev.outcome_report.report_id] if ev.outcome_report else []
                    ),
                    secondary_report_ids=(
                        [ev.secondary_report.report_id] if ev.secondary_report else []
                    ),
                )
            )
            continue

        # Multi-delivery (scope_id, ad_id): pool only if safe & all confirmed
        any_non_poolable = any(
            ev.delivery.delivery_id in non_poolable_delivs for ev in group
        )
        all_confirmed = all(
            ev.primary.status == MetricStatus.CONFIRMED
            and ev.secondary.status == MetricStatus.CONFIRMED
            and ev.qualifying_outcomes is not None
            and ev.secondary.numerator is not None
            and ev.secondary.denominator is not None
            for ev in group
        )
        if not any_non_poolable and all_confirmed:
            tot_spend = round(sum(ev.delivery.spend_usd for ev in group), 2)
            tot_out = sum(ev.qualifying_outcomes or 0 for ev in group)
            tot_num = sum(ev.secondary.numerator or 0 for ev in group)
            tot_den = sum(ev.secondary.denominator or 0 for ev in group)
            unit_val = resolve_unit_outcome_value(
                request, ad_id, group[0].active_ad_limit
            )
            primary = compute_primary_metric(
                request, tot_spend, tot_out, MetricStatus.CONFIRMED, unit_val
            )
            if tot_den > 0:
                sec_val, meets = check_secondary_limit(
                    tot_num,
                    tot_den,
                    request.secondary_operator,
                    request.secondary_limit_pct,
                )
                secondary = SecondaryMetricResult(
                    name=request.secondary_metric,
                    value=sec_val,
                    unit="percent",
                    status=MetricStatus.CONFIRMED,
                    operator=request.secondary_operator.value,
                    limit=request.secondary_limit_pct,
                    meets_limit=meets,
                    numerator=tot_num,
                    denominator=tot_den,
                )
            else:
                secondary = evaluate_secondary_metric(None, request)
            eff_cap, rem_cap, reasons = compute_effective_cap(
                group[0].scope, group[0].active_ad_limit
            )
            if secondary.meets_limit is False:
                reasons.append(
                    f"Pooled secondary metric {secondary.value}% fails {secondary.operator} {secondary.limit}%."
                )
            elif secondary.meets_limit is None:
                reasons.append("Pooled secondary metric is unavailable.")
            candidates.append(
                CandidateEvaluation(
                    scope_id=scope_id,
                    ad_id=ad_id,
                    eligible_scope=(group[0].scope.eligible == 1),
                    delivery_ids=[ev.delivery.delivery_id for ev in group],
                    spend_usd=tot_spend,
                    qualifying_outcomes=tot_out,
                    primary=primary,
                    secondary=secondary,
                    effective_max_spend_usd=eff_cap,
                    remaining_capacity=rem_cap,
                    is_fundable=(len(reasons) == 0),
                    exclusion_reasons=reasons,
                    active_limit_id=(
                        group[0].active_ad_limit.limit_id
                        if group[0].active_ad_limit
                        else None
                    ),
                    outcome_report_ids=[
                        ev.outcome_report.report_id
                        for ev in group
                        if ev.outcome_report
                    ],
                    secondary_report_ids=[
                        ev.secondary_report.report_id
                        for ev in group
                        if ev.secondary_report
                    ],
                )
            )
        else:
            # Do not pool non-disjoint / unconfirmed multi-deliveries; fall back to first valid delivery or mark excluded
            ev0 = group[0]
            extra_reasons = list(ev0.exclusion_reasons)
            if any_non_poolable:
                extra_reasons.append(
                    "Multi-delivery arm flagged as non-poolable in ab_tests.assignment_method."
                )
            candidates.append(
                CandidateEvaluation(
                    scope_id=scope_id,
                    ad_id=ad_id,
                    eligible_scope=(ev0.scope.eligible == 1),
                    delivery_ids=[ev.delivery.delivery_id for ev in group],
                    spend_usd=ev0.delivery.spend_usd,
                    qualifying_outcomes=ev0.qualifying_outcomes,
                    primary=ev0.primary,
                    secondary=ev0.secondary,
                    effective_max_spend_usd=ev0.effective_max_spend_usd,
                    remaining_capacity=ev0.remaining_capacity,
                    is_fundable=False if any_non_poolable else ev0.is_fundable,
                    exclusion_reasons=extra_reasons,
                    active_limit_id=(
                        ev0.active_ad_limit.limit_id if ev0.active_ad_limit else None
                    ),
                    outcome_report_ids=(
                        [ev0.outcome_report.report_id] if ev0.outcome_report else []
                    ),
                    secondary_report_ids=(
                        [ev0.secondary_report.report_id] if ev0.secondary_report else []
                    ),
                )
            )
    return candidates


def build_case_evidence(
    retriever: EvidenceRetriever, request: MarketingRequest
) -> CaseEvidenceBundle:
    """Retrieve all cutoff-safe evidence and compute deterministic evaluations for one request."""
    brief = retriever.get_campaign_brief(request.campaign_id)
    scopes = retriever.get_case_scopes(request.case_id, eligible_only=False)
    scope_map = {s.scope_id: s for s in scopes}
    scope_ids = list(scope_map.keys())

    deliveries = retriever.get_deliveries_for_scopes(scope_ids, request.as_of)
    deliv_ids = [d.delivery_id for d in deliveries]
    ad_ids = [d.ad_id for d in deliveries]

    ads = retriever.get_ads_by_ids(ad_ids)
    outcome_list = retriever.get_outcome_reports(deliv_ids, request.as_of)
    sec_list = retriever.get_secondary_reports(deliv_ids, request.as_of)
    active_limits = retriever.get_latest_active_ad_limits(scope_ids, request.as_of)
    ab_tests = retriever.get_ab_tests(deliv_ids, request.as_of)
    video_segs = retriever.get_video_segment_metrics(deliv_ids, request.as_of)
    peer_benchmarks = retriever.get_peer_benchmarks(request.campaign_id, request.as_of)

    out_by_d: dict[str, list[OutcomeReport]] = {}
    for o in outcome_list:
        out_by_d.setdefault(o.delivery_id, []).append(o)

    sec_by_d: dict[str, list[SecondaryReport]] = {}
    for s in sec_list:
        sec_by_d.setdefault(s.delivery_id, []).append(s)

    evaluations: list[DeliveryPerformance] = []
    for d in deliveries:
        evaluations.append(
            evaluate_delivery(
                delivery=d,
                ad=ads[d.ad_id],
                scope=scope_map[d.scope_id],
                outcomes=out_by_d.get(d.delivery_id, []),
                secondaries=sec_by_d.get(d.delivery_id, []),
                active_limit=active_limits.get((d.scope_id, d.ad_id)),
                request=request,
            )
        )

    candidates = build_candidate_evaluations(evaluations, ab_tests, request)

    return CaseEvidenceBundle(
        request=request,
        brief=brief,
        scopes=scopes,
        deliveries=deliveries,
        ads=ads,
        outcome_reports_by_delivery=out_by_d,
        secondary_reports_by_delivery=sec_by_d,
        active_ad_limits=active_limits,
        ab_tests=ab_tests,
        video_segments_by_delivery=video_segs,
        peer_benchmarks=peer_benchmarks,
        evaluations=evaluations,
        candidates=candidates,
    )


def allocate_budget_deterministically(
    bundle: CaseEvidenceBundle,
) -> tuple[list[AllocationItem], float]:
    """Deterministic baseline allocator respecting caps, secondary limits, and block rules."""
    req = bundle.request
    remaining = req.budget_usd
    if remaining <= 0:
        return [], 0.0

    fundable = [c for c in bundle.candidates if c.is_fundable]
    if not fundable:
        return [], round(remaining, 2)

    # Map evaluations for block projections when needed
    eval_by_pair = {
        (ev.scope.scope_id, ev.ad.ad_id): ev for ev in bundle.evaluations
    }
    full_block = requires_complete_block(req.question)

    if full_block:
        best_item: tuple[float, CandidateEvaluation, float] | None = None
        for cand in fundable:
            ev = eval_by_pair.get((cand.scope_id, cand.ad_id))
            cap = cand.effective_max_spend_usd
            if cap is None or cap <= 0 or cap > remaining:
                continue
            if ev is None or ev.qualifying_outcomes is None or ev.delivery.spend_usd <= 0:
                continue
            unit_val = resolve_unit_outcome_value(
                req, cand.ad_id, ev.active_ad_limit
            )
            proj_out, proj_net = compute_projected_block_metrics(
                ev.delivery.spend_usd,
                ev.qualifying_outcomes,
                cap,
                unit_value_usd=unit_val,
                incentive_cost_usd=req.incentive_cost_usd or 0.0,
            )
            if req.objective == ObjectiveType.NET_VALUE:
                if proj_net is None or proj_net <= 0:
                    continue
                score = proj_net
            else:
                if proj_out is None or proj_out <= 0:
                    continue
                score = float(proj_out)
            if best_item is None or score > best_item[0]:
                best_item = (score, cand, cap)

        if best_item is None:
            return [], round(remaining, 2)
        _, winner, spend = best_item
        alloc_val: int | float = int(spend) if float(spend).is_integer() else round(spend, 2)
        unalloc = round(remaining - spend, 2)
        unalloc_val: int | float = int(unalloc) if float(unalloc).is_integer() else unalloc
        return [
            AllocationItem(
                ad_variant_id=winner.ad_id,
                scope={"scope_id": winner.scope_id},
                allocation_usd=alloc_val,
            )
        ], unalloc_val

    # Standard fractional / capped greedy allocation by objective efficiency
    def _sort_key(cand: CandidateEvaluation) -> tuple:
        if req.objective == ObjectiveType.COST_PER_OUTCOME:
            val = float(cand.primary.value) if cand.primary.value is not None else float("inf")
            return (val, -(cand.qualifying_outcomes or 0), cand.scope_id, cand.ad_id)
        if req.objective == ObjectiveType.NET_VALUE:
            ev = eval_by_pair.get((cand.scope_id, cand.ad_id))
            roi = ev.net_value_per_spend_usd if ev and ev.net_value_per_spend_usd is not None else -float("inf")
            return (-roi, -(float(cand.primary.value or 0.0)), cand.scope_id, cand.ad_id)
        # MAX_CONFIRMED_OUTCOMES: highest outcomes per dollar (lowest cost per outcome)
        eff = (
            (cand.qualifying_outcomes or 0) / cand.spend_usd
            if cand.spend_usd > 0
            else 0.0
        )
        return (-eff, -(cand.qualifying_outcomes or 0), cand.scope_id, cand.ad_id)

    # Track per-scope remaining cap across all funded ads in that scope
    scope_remaining: dict[str, float | None] = {
        sc.scope_id: sc.max_spend_usd for sc in bundle.scopes
    }

    allocations: list[AllocationItem] = []
    for cand in sorted(fundable, key=_sort_key):
        if remaining <= 1e-9:
            break
        sc_rem = scope_remaining.get(cand.scope_id)
        if sc_rem is not None and sc_rem <= 1e-9:
            continue
        limits_to_apply = [remaining]
        if cand.effective_max_spend_usd is not None:
            limits_to_apply.append(cand.effective_max_spend_usd)
        if sc_rem is not None:
            limits_to_apply.append(sc_rem)
        take = min(limits_to_apply)
        if take <= 1e-9:
            continue
        take_rounded = round(take, 2)
        alloc_val = int(take_rounded) if float(take_rounded).is_integer() else take_rounded
        allocations.append(
            AllocationItem(
                ad_variant_id=cand.ad_id,
                scope={"scope_id": cand.scope_id},
                allocation_usd=alloc_val,
            )
        )
        remaining = round(remaining - take_rounded, 2)
        if sc_rem is not None:
            scope_remaining[cand.scope_id] = round(sc_rem - take_rounded, 2)

    unalloc_final = int(remaining) if float(remaining).is_integer() else round(remaining, 2)
    return allocations, unalloc_final
