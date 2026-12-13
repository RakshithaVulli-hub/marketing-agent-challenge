# Phase 2.2 Report: Agent Efficiency & Request Optimization

## 1. Bottlenecks Addressed

In the Phase 2.1 live trace ([case_01.json](file:///c:/Users/raksh/marketing_request/hackerrank-orchestrate-december26/code/traces/phase2_1_live_single/case_01.json)), the agent required **6 sequential tool turns** (`29,485` input tokens, `$0.0274`, `174s`) before Turn 7 hit the 20 requests/day Free Tier limit:
- Turns 1–2 fetched static case evidence (`get_campaign_brief`, `get_case_scopes`, `get_ad_performance`, `get_ad_limits_and_capacity`, `get_ab_tests`, `get_creative_details`).
- Turn 3 called `validate_proposed_allocation(allocations=[])` purely as an exploratory probe for the baseline.
- Turn 4 called `validate_proposed_allocation` again with the actual allocation.
- Turn 6 called `get_delivery_details` separately.

## 2. Improvements Implemented

1. **Preloaded Cutoff-Safe Initial Evidence Bundle (`CaseToolRuntime.build_initial_evidence_bundle` in `code/agent/tool_registry.py`):**
   - Turn 1 now receives one compact, `as_of`-enforced JSON bundle containing `campaign_brief`, `scopes`, `performance_candidates`, `creatives` (plus `video_segments_by_delivery`, `active_ad_limits`, `ab_tests`, and `peer_benchmarks_available` index only when non-empty), and `deterministic_baseline`.
   - Measured initial bundle sizes: `case_01` = **9,014 bytes**; `case_12` = **22,837 bytes** (down from 65,989 cumulative input tokens across 4 turns in Phase 2).
   - Eliminates discovery tool turns (`get_campaign_brief`, `get_case_scopes`, `get_ad_performance`, `get_ad_limits_and_capacity`, `get_ab_tests`, `get_creative_details`) completely.

2. **Dynamic On-Demand Tool Filtering (`CaseToolRuntime.on_demand_tool_specs`):**
   - Exposes *only* genuinely optional tools applicable to the case: `get_delivery_details` (raw counts/funnel drill-down), `get_peer_benchmarks` (omitted when no peers exist), `inspect_creative_media` (omitted when ads are `text_only`), and `validate_proposed_allocation` (omitted when `budget_usd == 0` or no fundable candidates exist).
   - When `on_demand_tool_specs()` is empty, `MarketingDecisionAgent` sets `response_schema=ModelDecisionResponse` directly on Turn 1 (single-call completion).

3. **Blocking Empty Exploratory Validation & Canonical Deduplication (`code/agent/tool_registry.py`, `code/agent/marketing_agent.py`):**
   - `validate_proposed_allocation` schema now sets `"minItems": 1`, and `_tool_validate_allocation` rejects empty `allocations=[]` calls (`rejected_exploratory_probe=True`) without echoing the baseline.
   - `canonicalize_tool_signature()` sorts allocation entries (`scope_id`, `ad_variant_id`, `allocation_usd`), `delivery_ids`, and `ad_ids` so reordered identical tool calls are deduplicated across turns.

4. **Preserved Validation, Safety, and Trace Telemetry (`code/agent/tracer.py`, `code/agent/validator.py`):**
   - All `as_of` SQL filters, `PlanValidator` checks, `ModelDecisionResponse -> CampaignPlanOutput` deterministic metric hydration, and `build_safe_fallback` guarantees remain intact.
   - `AgentCaseTrace` now additionally records `preloaded_evidence_keys` and `deduplicated_or_blocked_calls` alongside `total_model_calls`, `total_input_tokens`, `total_output_tokens`, `tools_called`, `total_latency_ms`, `estimated_cost_usd`, `decision_source`, and `validation_results`.

## 3. Expected Turn & Cost Impact

| Workflow Category | Phase 2.1 Turns | Phase 2.2 Expected Turns (Mock-Verified) |
| --- | :---: | :---: |
| Standard quantitative / allocation case | 4–6 calls | **1 call** (preloaded evidence -> direct JSON) |
| Media / peer / override case (e.g., `case_01`) | 7+ calls | **2–3 calls** (Turn 1 parallel media/peer call -> Turn 2 final JSON) |

## 4. Files Modified & Created

- **Modified:**
  - `code/agent/tool_registry.py`
  - `code/agent/marketing_agent.py`
  - `code/agent/tracer.py`
  - `code/agent/__init__.py`
  - `code/tests/test_phase2_agent.py`
- **Created:**
  - `code/PHASE2_2_REPORT.md`

## 5. Offline Verification Results (Zero Live API Calls)

- **Unit Tests (`python -m unittest discover -s code/tests -v`):** **20 / 20 passed** (`OK` in `12.677s`), including new Phase 2.2 tests verifying:
  - `build_initial_evidence_bundle()` completeness and exclusion of preloaded tools from `on_demand_tool_specs()`.
  - Single-turn (`total_model_calls == 1`) mocked completion with full trace telemetry.
  - Rejection of empty `validate_proposed_allocation([])` probes (`minItems: 1` + `rejected_exploratory_probe=True`).
  - Canonical deduplication of reordered identical allocation validation calls.
- **37-Sample Validation (`python -m code.tests.validate_samples`):** **270 / 270** decision metric items matched, **37 / 37** budget reconciliations passed, **37 / 37** baseline allocations matched.
- **Strict Rules Verified:** Zero live Gemini calls made, 500 scored requests not executed, `dataset/` untouched, existing trace files preserved, no ZIP files created.
