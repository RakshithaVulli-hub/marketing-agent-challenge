"""Controlled Phase 2 check on a small, dynamically selected sample subset.

Selects one representative request per distinct feature category from
sample_marketing_requests.csv (without hardcoding case IDs or expected answers).
Runs Gemini live ONLY if GEMINI_API_KEY is configured; otherwise reports that
no API key is configured and exercises the full pipeline's safe-fallback,
trace-logging, and constraint-validation path without fabricating LLM calls.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from code.agent import (
    AgentTracer,
    CaseToolRuntime,
    LLMAuthError,
    MarketingDecisionAgent,
    MediaInspector,
    PlanValidator,
    create_llm_provider,
)
from code.models import MarketingRequest, ObjectiveType, SecondaryOperator
from code.tools import EvidenceRetriever, load_marketing_requests
from code.utils import AppConfig


def _select_representative_samples(
    requests: list[MarketingRequest], max_cases: int = 5
) -> list[MarketingRequest]:
    """Dynamically pick a diverse subset by objective/operator/budget/features."""
    selected: list[MarketingRequest] = []
    seen_ids: set[str] = set()

    def _pick(predicate) -> None:
        if len(selected) >= max_cases:
            return
        for r in requests:
            if r.case_id not in seen_ids and predicate(r):
                selected.append(r)
                seen_ids.add(r.case_id)
                return

    _pick(lambda r: r.objective == ObjectiveType.COST_PER_OUTCOME and r.budget_usd > 0)
    _pick(lambda r: r.objective == ObjectiveType.NET_VALUE)
    _pick(lambda r: r.objective == ObjectiveType.MAX_CONFIRMED_OUTCOMES)
    _pick(lambda r: r.secondary_operator == SecondaryOperator.GTE)
    _pick(lambda r: r.budget_usd == 0)
    return selected


def main() -> int:
    cfg = AppConfig.from_env()
    retriever = EvidenceRetriever(cfg.dataset_dir)
    sample_reqs = load_marketing_requests(cfg.dataset_dir / "sample_marketing_requests.csv")
    subset = _select_representative_samples(sample_reqs, max_cases=5)

    with (cfg.dataset_dir / "sample_output.csv").open("r", encoding="utf-8", newline="") as f:
        ref_out = {row["case_id"]: row for row in csv.DictReader(f)}

    api_key_present = bool(cfg.get_api_key("gemini"))
    print(f"Configured provider={cfg.llm_provider}, model={cfg.llm_model}")
    print(f"GEMINI_API_KEY present: {api_key_present}")

    provider = create_llm_provider(cfg) if api_key_present else None
    if not api_key_present:
        print(
            "NOTE: GEMINI_API_KEY is not set. Live Gemini API calls were NOT executed; "
            "running controlled trace, validation, and safe-fallback verification only."
        )

    trace_dir = cfg.repo_root / "code" / "traces" / "phase2_sample_check"
    # Clean previous check folder inside scratch-like check dir
    if trace_dir.exists():
        for p in trace_dir.glob("*"):
            if p.is_file():
                p.unlink()

    agent = MarketingDecisionAgent(
        retriever=retriever,
        provider=provider,
        media_inspector=MediaInspector(dataset_dir=cfg.dataset_dir, provider=provider),
        tracer=AgentTracer(trace_dir),
    )

    all_valid = True
    total_calls = 0
    total_in = 0
    total_out = 0
    total_tok = 0
    total_lat = 0.0
    total_cost = 0.0
    live_count = 0
    fallback_count = 0

    for req in subset:
        plan, trace = agent.run_case(req)
        runtime = CaseToolRuntime(retriever=retriever, request=req)
        vrep = PlanValidator.validate(plan, runtime)
        ref = ref_out[req.case_id]
        ref_allocs = {
            (a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"]))
            for a in json.loads(ref["allocations_json"])
        }
        got_allocs = {
            (a.ad_variant_id, a.scope["scope_id"], float(a.allocation_usd))
            for a in plan.allocations_json
        }
        mode = "FALLBACK" if trace.fallback_used else "LIVE_GEMINI"
        if trace.fallback_used:
            fallback_count += 1
        else:
            live_count += 1
        total_calls += trace.total_model_calls
        total_in += trace.total_input_tokens
        total_out += trace.total_output_tokens
        total_tok += trace.total_tokens
        total_lat += trace.total_latency_ms
        if trace.estimated_cost_usd is not None:
            total_cost += trace.estimated_cost_usd

        print(
            f"- {req.case_id} [{mode}] ({req.objective.value}, {req.secondary_operator.value}, "
            f"budget={req.budget_usd}): valid={vrep.is_valid}, alloc_match_ref={got_allocs == ref_allocs}, "
            f"dm={len(plan.decision_metrics_json)}, cr={len(plan.creative_recommendations_json)}, "
            f"comp={len(plan.comparisons_json)}, refs={len(plan.evidence_refs_json)}, "
            f"tools={[t.name for t in trace.tools_called]}, "
            f"calls={trace.total_model_calls}, in_tok={trace.total_input_tokens}, "
            f"out_tok={trace.total_output_tokens}, tot_tok={trace.total_tokens}, "
            f"latency_ms={trace.total_latency_ms}, cost_usd={trace.estimated_cost_usd}, "
            f"errors={trace.errors_and_retries}",
            flush=True,
        )
        if not vrep.is_valid:
            all_valid = False
            print("  validation errors:", vrep.errors)

    print(
        f"\nSummary: live={live_count}/{len(subset)}, fallback={fallback_count}/{len(subset)}, "
        f"calls={total_calls}, in_tokens={total_in}, out_tokens={total_out}, "
        f"total_tokens={total_tok}, latency_ms={round(total_lat, 2)}, "
        f"estimated_cost_usd={round(total_cost, 6)}"
    )
    print(f"Traces written to: {trace_dir}")
    return 0 if all_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
