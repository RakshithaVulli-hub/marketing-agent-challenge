"""Narrowly-scoped, cutoff-enforced tools exposed to the Gemini marketing agent."""

from __future__ import annotations

import json
from typing import Any

from code.models import (
    CaseEvidenceBundle,
    DeliveryPerformance,
    MarketingRequest,
)
from code.tools import (
    EvidenceRetriever,
    allocate_budget_deterministically,
)
from code.utils.text_parsers import (
    extract_ad_specific_values,
    extract_contribution_per_outcome,
    extract_test_spec,
    requires_complete_block,
)

from .llm_provider import LLMToolSpec, LLMUsage
from .media_inspector import MediaInspector


def _drop_none(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None}


def canonicalize_tool_signature(name: str, arguments: dict[str, Any] | None) -> str:
    """Build a canonical signature so reordered identical args deduplicate reliably."""
    args = dict(arguments or {})
    if name == "validate_proposed_allocation" and isinstance(args.get("allocations"), list):
        norm_allocs = sorted(
            [
                {
                    "ad_variant_id": str(a.get("ad_variant_id", "")),
                    "scope_id": str(a.get("scope_id", "")),
                    "allocation_usd": round(float(a.get("allocation_usd", 0.0)), 4),
                }
                for a in args["allocations"]
                if isinstance(a, dict)
            ],
            key=lambda x: (x["scope_id"], x["ad_variant_id"], x["allocation_usd"]),
        )
        args = {"allocations": norm_allocs}
    elif name == "get_delivery_details" and isinstance(args.get("delivery_ids"), list):
        args["delivery_ids"] = sorted(str(x) for x in args["delivery_ids"])
    elif name == "get_creative_details" and isinstance(args.get("ad_ids"), list):
        args["ad_ids"] = sorted(str(x) for x in args["ad_ids"])
    return f"{name}:{json.dumps(args, sort_keys=True)}"


class CaseToolRuntime:
    """Executes tool calls strictly within one request's as_of cutoff and case scope."""

    PRELOADED_TOOL_NAMES = frozenset(
        {
            "get_campaign_brief",
            "get_case_scopes",
            "get_ad_performance",
            "get_ad_limits_and_capacity",
            "get_ab_tests",
        }
    )

    def __init__(
        self,
        *,
        retriever: EvidenceRetriever,
        request: MarketingRequest,
        media_inspector: MediaInspector | None = None,
        bundle: CaseEvidenceBundle | None = None,
    ) -> None:
        self.retriever = retriever
        self.request = request
        self.media_inspector = media_inspector
        if bundle is not None:
            self._bundle = bundle
        else:
            from code.tools import build_case_evidence

            self._bundle = build_case_evidence(retriever, request)
        self.tool_usages: list[LLMUsage] = []
        self.retrieved_source_ids: set[str] = self._collect_valid_source_ids()

    @property
    def bundle(self) -> CaseEvidenceBundle:
        return self._bundle

    def _collect_valid_source_ids(self) -> set[str]:
        b = self._bundle
        ids: set[str] = {b.request.case_id, b.request.campaign_id}
        for sc in b.scopes:
            ids.add(sc.scope_id)
        for d in b.deliveries:
            ids.add(d.delivery_id)
            ids.add(d.ad_id)
        for ad_id in b.ads:
            ids.add(ad_id)
        for rows in b.outcome_reports_by_delivery.values():
            for o in rows:
                ids.add(o.report_id)
        for rows in b.secondary_reports_by_delivery.values():
            for s in rows:
                ids.add(s.report_id)
        for lim in b.active_ad_limits.values():
            ids.add(lim.limit_id)
        for comp in b.ab_tests:
            ids.add(comp.comparison_id)
        for rows in b.video_segments_by_delivery.values():
            for v in rows:
                ids.add(v.segment_report_id)
        for pb in b.peer_benchmarks:
            ids.add(pb.ad.ad_id)
            ids.add(pb.delivery.delivery_id)
            ids.add(pb.scope.scope_id)
            for o in pb.outcome_reports:
                ids.add(o.report_id)
            for s in pb.secondary_reports:
                ids.add(s.report_id)
            for v in pb.video_segments:
                ids.add(v.segment_report_id)
        return ids

    def build_initial_evidence_bundle(self) -> dict[str, Any]:
        """Assemble compact, cutoff-safe initial evidence to eliminate discovery turns."""
        brief_data = self._tool_campaign_brief({})
        scopes_data = self._tool_case_scopes({})
        perf_data = self._tool_ad_performance({})
        limits_data = self._tool_ad_limits({})
        ab_data = self._tool_ab_tests({})
        creative_data = self._tool_creative_details(
            {"include_video_segments": bool(self._bundle.video_segments_by_delivery)}
        )
        base_allocs, base_unalloc = allocate_budget_deterministically(self._bundle)

        payload: dict[str, Any] = {
            "campaign_brief": {
                "title": brief_data["title"],
                "about": brief_data["about"],
                "primary_metric_text": brief_data["primary_metric_text"],
                "qualifying_outcome_text": brief_data["qualifying_outcome_text"],
                "total_budget_text": brief_data["total_budget_text"],
                "testing_allowance_text": brief_data["testing_allowance_text"],
                "decision_deadline_text": brief_data["decision_deadline_text"],
                "parsed_terms": _drop_none(
                    {
                        "requires_complete_block": brief_data["request_constraints"].get(
                            "requires_complete_block"
                        ),
                        "parsed_ad_values_from_question": brief_data[
                            "request_constraints"
                        ].get("parsed_ad_values_from_question"),
                        "parsed_test_spec_from_question": brief_data[
                            "request_constraints"
                        ].get("parsed_test_spec_from_question"),
                    }
                ),
            },
            "scopes": scopes_data["scopes"],
            "performance_candidates": perf_data["candidates"],
            "creatives": creative_data["ads"],
            "deterministic_baseline": {
                "allocations": [
                    {
                        "ad_variant_id": a.ad_variant_id,
                        "scope_id": a.scope.scope_id,
                        "allocation_usd": a.allocation_usd,
                    }
                    for a in base_allocs
                ],
                "unallocated_budget_usd": base_unalloc,
            },
        }
        if limits_data["active_ad_limits"]:
            payload["active_ad_limits"] = limits_data["active_ad_limits"]
        if ab_data["ab_tests"]:
            payload["ab_tests"] = ab_data["ab_tests"]
        if creative_data.get("video_segments_by_delivery"):
            payload["video_segments_by_delivery"] = creative_data[
                "video_segments_by_delivery"
            ]
        if self._bundle.peer_benchmarks:
            payload["peer_benchmarks_available"] = [
                {
                    "ad_id": pb.ad.ad_id,
                    "brand": pb.ad.brand,
                    "media_type": pb.ad.media_type,
                }
                for pb in self._bundle.peer_benchmarks
            ]
        return payload

    def on_demand_tool_specs(self) -> list[LLMToolSpec]:
        """Return only the on-demand tools not already provided in the initial prompt."""
        specs: list[LLMToolSpec] = []
        if any(e.funnel_reports or len(self._bundle.deliveries) > len(self._bundle.candidates) for e in self._bundle.evaluations) or self._bundle.deliveries:
            specs.append(self._spec_delivery_details())
        if self._bundle.peer_benchmarks:
            specs.append(self._spec_peer_benchmarks())
        all_ads = list(self._bundle.ads.values()) + [
            pb.ad for pb in self._bundle.peer_benchmarks
        ]
        if any(ad.media_type != "text_only" and ad.existing_media_files for ad in all_ads):
            specs.append(self._spec_inspect_media())
        if self.request.budget_usd > 0 and any(c.is_fundable for c in self._bundle.candidates):
            specs.append(self._spec_validate_allocation())
        return specs

    @staticmethod
    def _spec_delivery_details() -> LLMToolSpec:
        return LLMToolSpec(
            name="get_delivery_details",
            description="Optional drill-down ONLY when raw delivery counts (impressions, clicks, interactions, video_starts) or funnel_reports (e.g., installs/starts) are needed beyond the preloaded performance summary.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "delivery_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Specific delivery_ids to inspect.",
                    },
                    "ad_id": {
                        "type": "string",
                        "description": "Optional ad_id filter if delivery_ids is omitted.",
                    },
                },
                "required": [],
            },
        )

    @staticmethod
    def _spec_peer_benchmarks() -> LLMToolSpec:
        return LLMToolSpec(
            name="get_peer_benchmarks",
            description="Retrieve peer (competitor) creatives, scope/offer context, and cutoff-filtered peer performance ONLY when the question asks about peer ads or benchmarks.",
            parameters_json_schema={"type": "object", "properties": {}, "required": []},
        )

    @staticmethod
    def _spec_inspect_media() -> LLMToolSpec:
        return LLMToolSpec(
            name="inspect_creative_media",
            description="Inspect image(s), carousel slides, or video frames for a specific ad_id ONLY when visual details, object counts, or video scene content affect the recommendation.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "ad_id": {"type": "string", "description": "Target ad_id to inspect."},
                    "focus_question": {
                        "type": "string",
                        "description": "Specific visual or video detail to check.",
                    },
                },
                "required": ["ad_id"],
            },
        )

    @staticmethod
    def _spec_validate_allocation() -> LLMToolSpec:
        return LLMToolSpec(
            name="validate_proposed_allocation",
            description="Validate a NON-EMPTY proposed allocation ONLY if proposing an allocation different from the preloaded deterministic_baseline. Never pass an empty list.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "allocations": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "properties": {
                                "ad_variant_id": {"type": "string"},
                                "scope_id": {"type": "string"},
                                "allocation_usd": {"type": "number"},
                            },
                            "required": ["ad_variant_id", "scope_id", "allocation_usd"],
                        },
                        "description": "Non-empty list of allocations to validate.",
                    }
                },
                "required": ["allocations"],
            },
        )

    @classmethod
    def tool_specs(cls) -> list[LLMToolSpec]:
        """Return full provider-neutral JSON Schema tool definitions."""
        return [
            LLMToolSpec(
                name="get_campaign_brief",
                description="Retrieve the shared campaign brief (goal, primary metric rule, qualifying outcome definition, campaign budget and deadline context).",
                parameters_json_schema={"type": "object", "properties": {}, "required": []},
            ),
            LLMToolSpec(
                name="get_case_scopes",
                description="Retrieve all eligible and ineligible scopes (markets, audiences, placements, spend caps) for the current case.",
                parameters_json_schema={"type": "object", "properties": {}, "required": []},
            ),
            LLMToolSpec(
                name="get_ad_performance",
                description="Retrieve concise cutoff-filtered performance summaries per (ad_id, scope_id) candidate, including metrics, statuses, effective caps, fundability, and source report IDs.",
                parameters_json_schema={"type": "object", "properties": {}, "required": []},
            ),
            cls._spec_delivery_details(),
            LLMToolSpec(
                name="get_ad_limits_and_capacity",
                description="Retrieve active ad-specific spend limits, remaining capacity, effective_max_spend_usd, and signed commercial/test terms from limit reasons visible at as_of.",
                parameters_json_schema={"type": "object", "properties": {}, "required": []},
            ),
            LLMToolSpec(
                name="get_ab_tests",
                description="Retrieve completed A/B comparisons visible by as_of, including arm deliveries, varied/held-fixed elements, pooling safety, and per-arm metrics.",
                parameters_json_schema={"type": "object", "properties": {}, "required": []},
            ),
            cls._spec_peer_benchmarks(),
            LLMToolSpec(
                name="get_creative_details",
                description="Retrieve ad copy, CTA labels, media types/paths (including split carousels), and video segment summaries. Pass ad_ids or include_video_segments=true for full video segment metrics.",
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "ad_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional list of ad_ids to filter. Omit for all case and peer ads.",
                        },
                        "include_video_segments": {
                            "type": "boolean",
                            "description": "Include full timestamped video segment metrics (default true when ad_ids is passed, false otherwise).",
                        },
                    },
                    "required": [],
                },
            ),
            cls._spec_inspect_media(),
            cls._spec_validate_allocation(),
        ]

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a tool call safely and return a JSON-serializable dict."""
        handlers = {
            "get_campaign_brief": self._tool_campaign_brief,
            "get_case_scopes": self._tool_case_scopes,
            "get_ad_performance": self._tool_ad_performance,
            "get_delivery_details": self._tool_delivery_details,
            "get_ad_limits_and_capacity": self._tool_ad_limits,
            "get_ab_tests": self._tool_ab_tests,
            "get_peer_benchmarks": self._tool_peer_benchmarks,
            "get_creative_details": self._tool_creative_details,
            "inspect_creative_media": self._tool_inspect_media,
            "validate_proposed_allocation": self._tool_validate_allocation,
        }
        handler = handlers.get(name)
        if handler is None:
            return {"error": f"Unknown tool {name!r}"}
        return handler(arguments or {})

    def _tool_campaign_brief(self, _: dict[str, Any]) -> dict[str, Any]:
        br = self._bundle.brief
        req = self._bundle.request
        return {
            "case_id": req.case_id,
            "campaign_id": br.campaign_id,
            "title": br.title,
            "about": br.about,
            "primary_metric_text": br.primary_metric_text,
            "qualifying_outcome_text": br.qualifying_outcome_text,
            "total_budget_text": br.total_budget_text,
            "testing_allowance_text": br.testing_allowance_text,
            "decision_deadline_text": br.decision_deadline_text,
            "request_constraints": _drop_none(
                {
                    "as_of": req.as_of,
                    "decision_deadline": req.decision_deadline,
                    "budget_usd": req.budget_usd,
                    "objective": req.objective.value,
                    "success_event": req.success_event,
                    "outcome_value_usd": req.outcome_value_usd,
                    "incentive_cost_usd": req.incentive_cost_usd,
                    "secondary_metric": req.secondary_metric,
                    "secondary_operator": req.secondary_operator.value,
                    "secondary_limit_pct": req.secondary_limit_pct,
                    "requires_complete_block": requires_complete_block(req.question)
                    or None,
                    "parsed_ad_values_from_question": extract_ad_specific_values(
                        req.question
                    )
                    or None,
                    "parsed_test_spec_from_question": (
                        _drop_none(ts.__dict__)
                        if (ts := extract_test_spec(req.question))
                        else None
                    ),
                }
            ),
        }

    def _tool_case_scopes(self, _: dict[str, Any]) -> dict[str, Any]:
        return {
            "case_id": self.request.case_id,
            "scopes": [
                _drop_none(sc.model_dump(exclude={"case_id"}))
                for sc in self._bundle.scopes
            ],
        }

    def _tool_ad_performance(self, _: dict[str, Any]) -> dict[str, Any]:
        """Return compact, non-duplicated candidate performance summaries."""
        evals_by_pair: dict[tuple[str, str], list[DeliveryPerformance]] = {}
        for ev in self._bundle.evaluations:
            evals_by_pair.setdefault((ev.ad.ad_id, ev.scope.scope_id), []).append(ev)

        scope_map = {sc.scope_id: sc for sc in self._bundle.scopes}
        candidates_out: list[dict[str, Any]] = []
        for c in self._bundle.candidates:
            evs = evals_by_pair.get((c.ad_id, c.scope_id), [])
            sc = scope_map.get(c.scope_id)
            ev0 = evs[0] if evs else None

            sec_summary = _drop_none(
                {
                    "value": c.secondary.value,
                    "status": c.secondary.status.value,
                    "meets_limit": c.secondary.meets_limit,
                    "num": c.secondary.numerator,
                    "den": c.secondary.denominator,
                    "settles_on": c.secondary.settles_on,
                    "settles_before_deadline": c.secondary.settles_before_deadline,
                }
            )
            item: dict[str, Any] = {
                "ad_id": c.ad_id,
                "scope_id": c.scope_id,
                "eligible": c.eligible_scope,
                "region": (sc.region or sc.country) if sc else None,
                "delivery_ids": c.delivery_ids,
                "delivery_dates": [e.delivery.delivery_date for e in evs],
                "spend_usd": c.spend_usd,
                "qualifying_outcomes": c.qualifying_outcomes,
                "primary": {
                    "value": c.primary.value,
                    "status": c.primary.status.value,
                },
                "secondary": sec_summary,
                "is_fundable": c.is_fundable,
            }
            if c.effective_max_spend_usd is not None:
                item["effective_cap_usd"] = c.effective_max_spend_usd
            if c.remaining_capacity is not None:
                item["remaining_capacity"] = c.remaining_capacity
            if c.exclusion_reasons:
                item["exclusion_reasons"] = c.exclusion_reasons
            if c.outcome_report_ids:
                item["outcome_report_ids"] = c.outcome_report_ids
                if ev0 and ev0.outcome_report:
                    item["outcome_reported_on"] = ev0.outcome_report.reported_on
                    if ev0.outcome_report.measurement_definition:
                        item["outcome_note"] = ev0.outcome_report.measurement_definition
            if c.secondary_report_ids:
                item["secondary_report_ids"] = c.secondary_report_ids
                if ev0 and ev0.secondary_report:
                    item["secondary_reported_on"] = ev0.secondary_report.reported_on
                    item["secondary_window_days"] = ev0.secondary_report.window_days
            if c.active_limit_id:
                item["active_limit_id"] = c.active_limit_id
            if ev0:
                if ev0.projected_outcomes_at_cap is not None:
                    item["projected_outcomes_at_cap"] = ev0.projected_outcomes_at_cap
                if ev0.projected_net_value_at_cap is not None:
                    item["projected_net_value_at_cap"] = ev0.projected_net_value_at_cap
                if ev0.net_value_per_spend_usd is not None:
                    item["net_value_per_spend_usd"] = ev0.net_value_per_spend_usd
            if any(bool(e.funnel_reports) for e in evs):
                item["has_funnel_reports"] = True
            candidates_out.append(_drop_none(item))

        req = self.request
        return {
            "case_id": req.case_id,
            "as_of": req.as_of,
            "decision_deadline": req.decision_deadline,
            "objective": req.objective.value,
            "primary_unit": (
                "count" if req.objective.value == "max_confirmed_outcomes" else "USD"
            ),
            "secondary_rule": (
                f"{req.secondary_metric} {req.secondary_operator.value} "
                f"{req.secondary_limit_pct}%"
            ),
            "candidates": candidates_out,
        }

    def _tool_delivery_details(self, args: dict[str, Any]) -> dict[str, Any]:
        """On-demand drill-down for raw delivery metrics, funnel counts, and reports."""
        target_dids = set(args.get("delivery_ids") or [])
        target_ad = str(args.get("ad_id") or "").strip()

        details = []
        for ev in self._bundle.evaluations:
            did = ev.delivery.delivery_id
            if target_dids and did not in target_dids:
                continue
            if target_ad and ev.ad.ad_id != target_ad:
                continue
            details.append(
                _drop_none(
                    {
                        "delivery": _drop_none(ev.delivery.model_dump()),
                        "outcome_reports": [
                            _drop_none(o.model_dump())
                            for o in self._bundle.outcome_reports_by_delivery.get(did, [])
                        ],
                        "secondary_reports": [
                            _drop_none(s.model_dump())
                            for s in self._bundle.secondary_reports_by_delivery.get(did, [])
                        ],
                        "video_segments": [
                            _drop_none(v.model_dump())
                            for v in self._bundle.video_segments_by_delivery.get(did, [])
                        ]
                        or None,
                    }
                )
            )
        return {
            "case_id": self.request.case_id,
            "as_of": self.request.as_of,
            "deliveries": details,
        }

    def _tool_ad_limits(self, _: dict[str, Any]) -> dict[str, Any]:
        limits_out = []
        for (_, _), lim in sorted(self._bundle.active_ad_limits.items()):
            parsed_contrib = extract_contribution_per_outcome(lim.reason)
            parsed_test = extract_test_spec(lim.reason)
            limits_out.append(
                _drop_none(
                    {
                        **lim.model_dump(),
                        "parsed_contribution_per_outcome_usd": parsed_contrib,
                        "parsed_test_spec": (
                            _drop_none(parsed_test.__dict__) if parsed_test else None
                        ),
                    }
                )
            )
        return {
            "case_id": self.request.case_id,
            "as_of": self.request.as_of,
            "active_ad_limits": limits_out,
            "scope_caps": {
                sc.scope_id: _drop_none(
                    {"eligible": sc.eligible, "max_spend_usd": sc.max_spend_usd}
                )
                for sc in self._bundle.scopes
            },
        }

    def _tool_ab_tests(self, _: dict[str, Any]) -> dict[str, Any]:
        ev_by_deliv = {ev.delivery.delivery_id: ev for ev in self._bundle.evaluations}
        comps_out = []
        for comp in self._bundle.ab_tests:
            arms_detail = {}
            for arm_id, arm_rows in comp.arms.items():
                arm_deliveries = []
                for row in arm_rows:
                    ev = ev_by_deliv.get(row.delivery_id)
                    arm_deliveries.append(
                        _drop_none(
                            {
                                "delivery_id": row.delivery_id,
                                "ad_id": row.ad_id,
                                "scope_id": row.scope_id,
                                "assignment_method": row.assignment_method,
                                "spend_usd": ev.delivery.spend_usd if ev else None,
                                "qualifying_outcomes": (
                                    ev.qualifying_outcomes if ev else None
                                ),
                                "primary": ev.primary.model_dump() if ev else None,
                                "secondary": (
                                    _drop_none(
                                        ev.secondary.model_dump(
                                            exclude={"settles_on", "settles_before_deadline"}
                                        )
                                    )
                                    if ev
                                    else None
                                ),
                                "outcome_report_id": (
                                    ev.outcome_report.report_id
                                    if ev and ev.outcome_report
                                    else None
                                ),
                                "secondary_report_id": (
                                    ev.secondary_report.report_id
                                    if ev and ev.secondary_report
                                    else None
                                ),
                            }
                        )
                    )
                arms_detail[arm_id] = arm_deliveries
            comps_out.append(
                _drop_none(
                    {
                        "comparison_id": comp.comparison_id,
                        "reported_on": comp.reported_on,
                        "changed_element": comp.changed_element,
                        "held_fixed": comp.held_fixed,
                        "has_multi_delivery_arm": comp.has_multi_delivery_arm,
                        "is_poolable": comp.is_poolable,
                        "pooling_note": comp.pooling_note,
                        "arms": arms_detail,
                    }
                )
            )
        return {
            "case_id": self.request.case_id,
            "as_of": self.request.as_of,
            "ab_tests": comps_out,
        }

    def _tool_peer_benchmarks(self, _: dict[str, Any]) -> dict[str, Any]:
        peers_out = []
        for pb in self._bundle.peer_benchmarks:
            peers_out.append(
                _drop_none(
                    {
                        "ad": _drop_none(
                            {
                                "ad_id": pb.ad.ad_id,
                                "brand": pb.ad.brand,
                                "ad_copy": pb.ad.ad_copy,
                                "cta": pb.ad.cta,
                                "media_type": pb.ad.media_type,
                                "media_files": pb.ad.media_files or None,
                            }
                        ),
                        "scope": _drop_none(
                            pb.scope.model_dump(
                                exclude={"case_id", "eligible", "max_spend_usd"}
                            )
                        ),
                        "delivery": _drop_none(pb.delivery.model_dump()),
                        "outcome_reports": [
                            _drop_none(o.model_dump()) for o in pb.outcome_reports
                        ]
                        or None,
                        "secondary_reports": [
                            _drop_none(s.model_dump()) for s in pb.secondary_reports
                        ]
                        or None,
                    }
                )
            )
        return {
            "case_id": self.request.case_id,
            "campaign_id": self.request.campaign_id,
            "as_of": self.request.as_of,
            "peer_benchmarks": peers_out,
        }

    def _tool_creative_details(self, args: dict[str, Any]) -> dict[str, Any]:
        filter_ids = set(args.get("ad_ids") or [])
        include_vsegs = args.get("include_video_segments")
        if include_vsegs is None:
            include_vsegs = bool(filter_ids)

        all_ads = dict(self._bundle.ads)
        for pb in self._bundle.peer_benchmarks:
            all_ads.setdefault(pb.ad.ad_id, pb.ad)

        ads_out = []
        for ad_id in sorted(all_ads.keys()):
            if filter_ids and ad_id not in filter_ids:
                continue
            ad = all_ads[ad_id]
            ads_out.append(
                _drop_none(
                    {
                        "ad_id": ad.ad_id,
                        "ad_source": ad.ad_source,
                        "brand": ad.brand,
                        "ad_copy": ad.ad_copy,
                        "cta": ad.cta,
                        "media_type": ad.media_type,
                        "media_files": ad.media_files or None,
                    }
                )
            )

        deliv_ad_map = {d.delivery_id: d.ad_id for d in self._bundle.deliveries}
        vsegs_out: dict[str, list[dict[str, Any]]] = {}
        vseg_index: dict[str, list[str]] = {}
        for did, segs in self._bundle.video_segments_by_delivery.items():
            ad_id = deliv_ad_map.get(did)
            if filter_ids and ad_id not in filter_ids:
                continue
            if ad_id:
                vseg_index.setdefault(ad_id, []).append(did)
            if include_vsegs:
                vsegs_out[did] = [
                    _drop_none(
                        {
                            "segment_report_id": s.segment_report_id,
                            "timestamp_label": s.timestamp_label,
                            "playbacks_at_start": s.playbacks_at_start,
                            "playbacks_at_end": s.playbacks_at_end,
                            "cta_clicks": s.cta_clicks,
                            "retention_pct": s.retention_pct,
                            "cta_clicks_per_100_starts": s.cta_clicks_per_100_starts,
                        }
                    )
                    for s in segs
                ]

        out: dict[str, Any] = {
            "case_id": self.request.case_id,
            "ads": ads_out,
        }
        if include_vsegs:
            out["video_segments_by_delivery"] = vsegs_out
        elif vseg_index:
            out["video_segment_deliveries_by_ad"] = vseg_index
        return out

    def _tool_inspect_media(self, args: dict[str, Any]) -> dict[str, Any]:
        ad_id = str(args.get("ad_id", "")).strip()
        focus_q = str(
            args.get(
                "focus_question",
                "Describe key visual details, counts, on-screen text, offers, and scene timestamps if video.",
            )
        )
        all_ads = dict(self._bundle.ads)
        for pb in self._bundle.peer_benchmarks:
            all_ads.setdefault(pb.ad.ad_id, pb.ad)
        ad = all_ads.get(ad_id)
        if ad is None:
            return {
                "error": f"Ad {ad_id!r} not found in case or peer ads for {self.request.case_id}."
            }
        if self.media_inspector is None:
            return {
                "ad_id": ad_id,
                "media_type": ad.media_type,
                "status": "unavailable",
                "limitation": "MediaInspector not configured.",
            }
        obs, usage = self.media_inspector.inspect_ad(ad, focus_q)
        if usage is not None:
            self.tool_usages.append(usage)
        return obs

    def _tool_validate_allocation(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_allocs = args.get("allocations") or []
        if not raw_allocs:
            return {
                "valid": False,
                "rejected_exploratory_probe": True,
                "error": (
                    "Empty allocation validation is disabled. Use the deterministic_baseline "
                    "already provided in the prompt, or validate a non-empty proposed allocation."
                ),
            }

        cand_map = {(c.ad_id, c.scope_id): c for c in self._bundle.candidates}
        scope_map = {sc.scope_id: sc for sc in self._bundle.scopes}
        errors: list[str] = []
        total = 0.0
        scope_totals: dict[str, float] = {}

        for item in raw_allocs:
            ad_id = str(item.get("ad_variant_id", ""))
            scope_id = str(item.get("scope_id", ""))
            amt = float(item.get("allocation_usd", 0.0))
            if amt <= 0:
                errors.append(
                    f"Allocation for ({ad_id}, {scope_id}) must be > 0, got {amt}."
                )
                continue
            cand = cand_map.get((ad_id, scope_id))
            if cand is None:
                errors.append(
                    f"({ad_id}, {scope_id}) has no historical delivery in {self.request.case_id}."
                )
                continue
            if not cand.is_fundable:
                errors.append(
                    f"({ad_id}, {scope_id}) is not fundable: {'; '.join(cand.exclusion_reasons)}"
                )
            if (
                cand.effective_max_spend_usd is not None
                and amt > cand.effective_max_spend_usd + 1e-6
            ):
                errors.append(
                    f"({ad_id}, {scope_id}) allocation {amt} exceeds cap {cand.effective_max_spend_usd}."
                )
            total += amt
            scope_totals[scope_id] = scope_totals.get(scope_id, 0.0) + amt

        for sid, stot in scope_totals.items():
            sc = scope_map.get(sid)
            if sc and sc.max_spend_usd is not None and stot > sc.max_spend_usd + 1e-6:
                errors.append(
                    f"Total spend {stot} in {sid} exceeds scope cap {sc.max_spend_usd}."
                )

        if total > self.request.budget_usd + 1e-6:
            errors.append(
                f"Total allocated {total} exceeds request budget {self.request.budget_usd}."
            )

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "proposed_total_usd": round(total, 2),
            "proposed_unallocated_usd": round(self.request.budget_usd - total, 2),
        }
