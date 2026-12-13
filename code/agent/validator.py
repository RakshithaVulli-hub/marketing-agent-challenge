"""Strict output contract validator and deterministic safe fallback builder."""

from __future__ import annotations

from dataclasses import dataclass

from code.models import (
    CampaignPlanOutput,
    DecisionMetricItem,
    EvidenceRefItem,
)
from code.tools import allocate_budget_deterministically

from .tool_registry import CaseToolRuntime


@dataclass(frozen=True)
class ValidationReport:
    """Result of validating a CampaignPlanOutput against deterministic truth."""

    is_valid: bool
    errors: list[str]
    warnings: list[str]


class PlanValidator:
    """Validates LLM-generated CampaignPlanOutput against Phase 1 deterministic constraints."""

    @staticmethod
    def validate(
        plan: CampaignPlanOutput, runtime: CaseToolRuntime
    ) -> ValidationReport:
        errors: list[str] = []
        warnings: list[str] = []
        bundle = runtime.bundle
        req = bundle.request

        if plan.case_id != req.case_id:
            errors.append(f"case_id mismatch: got {plan.case_id!r}, expected {req.case_id!r}.")

        cand_map = {(c.ad_id, c.scope_id): c for c in bundle.candidates}
        scope_map = {s.scope_id: s for s in bundle.scopes}
        valid_comp_ids = {c.comparison_id for c in bundle.ab_tests}

        # 1. Validate allocations & budget reconciliation
        alloc_total = 0.0
        scope_totals: dict[str, float] = {}
        seen_pairs: set[tuple[str, str]] = set()
        for alloc in plan.allocations_json:
            sid = alloc.scope.get("scope_id", "")
            pair = (alloc.ad_variant_id, sid)
            amt = float(alloc.allocation_usd)
            if pair in seen_pairs:
                errors.append(f"Duplicate allocation entry for {pair}.")
            seen_pairs.add(pair)

            if amt <= 0:
                errors.append(f"Allocation for {pair} must be > 0, got {amt}.")

            cand = cand_map.get(pair)
            if cand is None:
                errors.append(f"Allocated pair {pair} has no valid delivery in {req.case_id}.")
            else:
                if not cand.is_fundable:
                    errors.append(
                        f"Allocated pair {pair} is not fundable: {'; '.join(cand.exclusion_reasons)}"
                    )
                if (
                    cand.effective_max_spend_usd is not None
                    and amt > cand.effective_max_spend_usd + 1e-6
                ):
                    errors.append(
                        f"Allocation {amt} for {pair} exceeds effective cap {cand.effective_max_spend_usd}."
                    )
            alloc_total += amt
            scope_totals[sid] = scope_totals.get(sid, 0.0) + amt

        for sid, stot in scope_totals.items():
            sc = scope_map.get(sid)
            if sc is None:
                errors.append(f"Allocated scope_id {sid!r} does not belong to {req.case_id}.")
            elif sc.eligible != 1:
                errors.append(f"Allocated scope_id {sid!r} is ineligible.")
            elif sc.max_spend_usd is not None and stot > sc.max_spend_usd + 1e-6:
                errors.append(
                    f"Total spend {stot} in {sid} exceeds scope cap {sc.max_spend_usd}."
                )

        if float(plan.unallocated_budget_usd) < -1e-6:
            errors.append(
                f"unallocated_budget_usd cannot be negative: {plan.unallocated_budget_usd}."
            )
        if abs((alloc_total + float(plan.unallocated_budget_usd)) - req.budget_usd) > 1e-4:
            errors.append(
                f"Budget mismatch: allocations ({alloc_total}) + unallocated "
                f"({plan.unallocated_budget_usd}) != budget ({req.budget_usd})."
            )

        # 2. Validate decision_metrics_json against deterministic calculations
        if not plan.decision_metrics_json and bundle.candidates:
            errors.append("decision_metrics_json must not be empty when candidates exist.")

        for dm in plan.decision_metrics_json:
            sid = dm.scope.get("scope_id", "")
            pair = (dm.ad_variant_id, sid)
            cand = cand_map.get(pair)
            if cand is None:
                errors.append(f"decision_metrics_json references unknown pair {pair}.")
                continue

            if dm.primary.name != cand.primary.name:
                errors.append(
                    f"Primary name mismatch for {pair}: {dm.primary.name!r} vs {cand.primary.name!r}."
                )
            if dm.primary.status != cand.primary.status:
                errors.append(
                    f"Primary status mismatch for {pair}: {dm.primary.status.value!r} vs {cand.primary.status.value!r}."
                )
            if cand.primary.value is None and dm.primary.value is not None:
                errors.append(
                    f"Primary value for {pair} must be null when status={cand.primary.status.value}, got {dm.primary.value}."
                )
            elif (
                cand.primary.value is not None
                and (
                    dm.primary.value is None
                    or abs(float(dm.primary.value) - float(cand.primary.value)) > 0.05
                )
            ):
                errors.append(
                    f"Primary value mismatch for {pair}: got {dm.primary.value}, expected {cand.primary.value}."
                )

            if dm.secondary.status != cand.secondary.status:
                errors.append(
                    f"Secondary status mismatch for {pair}: {dm.secondary.status.value!r} vs {cand.secondary.status.value!r}."
                )
            if dm.secondary.operator != cand.secondary.operator:
                errors.append(
                    f"Secondary operator mismatch for {pair}: {dm.secondary.operator!r} vs {cand.secondary.operator!r}."
                )
            if abs(float(dm.secondary.limit) - float(cand.secondary.limit)) > 1e-6:
                errors.append(
                    f"Secondary limit mismatch for {pair}: {dm.secondary.limit} vs {cand.secondary.limit}."
                )
            if dm.secondary.meets_limit != cand.secondary.meets_limit:
                errors.append(
                    f"Secondary meets_limit mismatch for {pair}: {dm.secondary.meets_limit} vs {cand.secondary.meets_limit}."
                )
            if cand.secondary.value is None and dm.secondary.value is not None:
                errors.append(
                    f"Secondary value for {pair} must be null when status={cand.secondary.status.value}, got {dm.secondary.value}."
                )
            elif (
                cand.secondary.value is not None
                and (
                    dm.secondary.value is None
                    or abs(float(dm.secondary.value) - float(cand.secondary.value)) > 0.05
                )
            ):
                errors.append(
                    f"Secondary value mismatch for {pair}: got {dm.secondary.value}, expected {cand.secondary.value}."
                )

        # 3. Validate comparisons_json
        for comp in plan.comparisons_json:
            if comp.status == "analyzed":
                if not comp.comparison_id or comp.comparison_id not in valid_comp_ids:
                    errors.append(
                        f"Analyzed comparison references invalid or post-cutoff comparison_id {comp.comparison_id!r}."
                    )
            elif comp.status == "proposed":
                if comp.comparison_id is not None:
                    errors.append(
                        f"Proposed comparison must have comparison_id=null, got {comp.comparison_id!r}."
                    )
                if (
                    comp.available_for_test_usd is not None
                    and abs(
                        float(comp.available_for_test_usd)
                        - float(plan.unallocated_budget_usd)
                    )
                    > 0.01
                ):
                    errors.append(
                        f"Proposed comparison available_for_test_usd ({comp.available_for_test_usd}) "
                        f"does not match unallocated_budget_usd ({plan.unallocated_budget_usd})."
                    )
            else:
                errors.append(f"Invalid comparison status {comp.status!r}.")

        # 4. Validate creative_recommendations_json
        for cr in plan.creative_recommendations_json:
            if cr.ad_variant_id is not None and cr.ad_variant_id not in runtime.retrieved_source_ids:
                errors.append(
                    f"Creative recommendation references unknown ad_variant_id {cr.ad_variant_id!r}."
                )
            if cr.source_id is not None and cr.source_id not in runtime.retrieved_source_ids:
                errors.append(
                    f"Creative recommendation references unknown or post-cutoff source_id {cr.source_id!r}."
                )

        # 5. Validate evidence_refs_json against cutoff-safe retrieved IDs
        if not plan.evidence_refs_json:
            errors.append("evidence_refs_json must cite retrieved cutoff-valid source IDs.")
        for ref in plan.evidence_refs_json:
            if ref.source_id not in runtime.retrieved_source_ids:
                errors.append(
                    f"evidence_refs_json cites unknown or post-cutoff source_id {ref.source_id!r}."
                )

        if not plan.rationale or not plan.rationale.strip():
            errors.append("rationale must be non-empty.")

        # Advisory warning if budget was left unallocated despite fundable headroom (not an error; e.g. case holds)
        if not errors and float(plan.unallocated_budget_usd) > 0:
            warnings.append(
                f"Unallocated budget is {plan.unallocated_budget_usd} USD; verify this matches caps or question constraints."
            )

        return ValidationReport(
            is_valid=(len(errors) == 0),
            errors=errors,
            warnings=warnings,
        )


def build_safe_fallback(
    runtime: CaseToolRuntime, failure_reason: str
) -> CampaignPlanOutput:
    """Produce a guaranteed constraint-compliant fallback plan using Phase 1 deterministic tools."""
    bundle = runtime.bundle
    req = bundle.request
    allocs, unalloc = allocate_budget_deterministically(bundle)

    dm_items: list[DecisionMetricItem] = []
    ev_refs: list[EvidenceRefItem] = [
        EvidenceRefItem(
            source_id=req.case_id,
            detail=f"Objective {req.objective.value}, budget ${req.budget_usd}, cutoff {req.as_of}, limit {req.secondary_metric} {req.secondary_operator.value} {req.secondary_limit_pct}%.",
        )
    ]
    seen_refs: set[str] = {req.case_id}

    def _add_ref(sid: str, detail: str) -> None:
        if sid not in seen_refs:
            seen_refs.add(sid)
            ev_refs.append(EvidenceRefItem(source_id=sid, detail=detail))

    for sc in bundle.scopes:
        _add_ref(
            sc.scope_id,
            f"eligible={sc.eligible}, max_spend_usd={sc.max_spend_usd}, region={sc.region or sc.country}.",
        )

    for cand in bundle.candidates:
        dm_items.append(
            DecisionMetricItem(
                ad_variant_id=cand.ad_id,
                scope={"scope_id": cand.scope_id},
                spend_usd=cand.spend_usd,
                qualifying_outcomes=cand.qualifying_outcomes,
                primary=cand.primary,
                secondary=cand.secondary,
            )
        )
        for did in cand.delivery_ids:
            _add_ref(did, f"Historical delivery for {cand.ad_id} in {cand.scope_id}.")
        for oid in cand.outcome_report_ids:
            _add_ref(oid, f"Qualifying outcome report ({cand.primary.status.value}).")
        for sid in cand.secondary_report_ids:
            _add_ref(sid, f"Secondary metric report ({cand.secondary.status.value}).")
        if cand.active_limit_id:
            _add_ref(cand.active_limit_id, f"Active ad limit at cutoff {req.as_of}.")

    if allocs:
        alloc_desc = ", ".join(
            f"{a.ad_variant_id} in {a.scope['scope_id']} (${a.allocation_usd})"
            for a in allocs
        )
        rationale = (
            f"Deterministic constraint-verified fallback allocation: {alloc_desc}; "
            f"unallocated ${unalloc}. (LLM step fallback: {failure_reason})"
        )
    else:
        rationale = (
            f"No eligible, limit-compliant placement could be funded at cutoff {req.as_of}; "
            f"${unalloc} left unallocated. (LLM step fallback: {failure_reason})"
        )

    return CampaignPlanOutput(
        case_id=req.case_id,
        allocations_json=allocs,
        unallocated_budget_usd=unalloc,
        decision_metrics_json=dm_items,
        creative_recommendations_json=[],
        comparisons_json=[],
        evidence_refs_json=ev_refs,
        rationale=rationale,
    )
