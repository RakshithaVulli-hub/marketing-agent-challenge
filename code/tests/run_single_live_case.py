"""Prepared single-case live Gemini end-to-end verification script.

Do NOT execute automatically when daily Free Tier quota is exhausted.
Run explicitly only after quota resets or with a billed API key:
    python -u -m code.tests.run_single_live_case
"""

from __future__ import annotations

import json
import sys

from code.agent import (
    AgentTracer,
    CaseToolRuntime,
    MarketingDecisionAgent,
    MediaInspector,
    PlanValidator,
    create_llm_provider,
)
from code.tools import EvidenceRetriever, load_marketing_requests
from code.utils import AppConfig


def main() -> int:
    cfg = AppConfig.from_env()
    if not cfg.get_api_key("gemini"):
        print("ERROR: GEMINI_API_KEY is not configured.", file=sys.stderr)
        return 2

    retriever = EvidenceRetriever(cfg.dataset_dir)
    sample_reqs = load_marketing_requests(cfg.dataset_dir / "sample_marketing_requests.csv")
    if not sample_reqs:
        print("ERROR: No sample requests found.", file=sys.stderr)
        return 2

    # Select the first sample request dynamically (no hardcoded case ID)
    req = sample_reqs[0]
    provider = create_llm_provider(cfg)
    trace_dir = cfg.repo_root / "code" / "traces" / "phase2_1_live_single"
    agent = MarketingDecisionAgent(
        retriever=retriever,
        provider=provider,
        media_inspector=MediaInspector(
            dataset_dir=cfg.dataset_dir,
            provider=provider,
            cache_path=trace_dir / "media_cache.json",
        ),
        tracer=AgentTracer(trace_dir),
    )

    plan, trace = agent.run_case(req)
    runtime = CaseToolRuntime(retriever=retriever, request=req)
    vrep = PlanValidator.validate(plan, runtime)

    print(f"case_id: {req.case_id}")
    print(f"decision_source: {trace.decision_source}")
    print(f"fallback_used: {trace.fallback_used}")
    print(f"validation_passed: {vrep.is_valid}")
    print(f"tools_called: {[t.name for t in trace.tools_called]}")
    print(
        f"usage: calls={trace.total_model_calls}, in_tokens={trace.total_input_tokens}, "
        f"out_tokens={trace.total_output_tokens}, total_tokens={trace.total_tokens}, "
        f"latency_ms={trace.total_latency_ms}, estimated_cost_usd={trace.estimated_cost_usd}"
    )
    print(f"errors_and_retries: {trace.errors_and_retries}")
    print(f"trace_file: {trace_dir / (req.case_id + '.json')}")

    if trace.fallback_used or trace.decision_source != "gemini" or not vrep.is_valid:
        print("FAIL: Output was not a validated pure Gemini decision.", file=sys.stderr)
        return 1
    print("SUCCESS: Pure Gemini decision validated end-to-end.")
    print(json.dumps(plan.to_csv_row(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
