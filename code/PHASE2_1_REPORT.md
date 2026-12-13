# Phase 2.1 Report: Gemini Agent Stabilization

## 1. Root Causes Discovered

Inspecting `code/traces/phase2_sample_check/case_01.json`, `case_12.json`, and `CampaignPlanOutput.model_json_schema()` identified three exact causes:

1. **Unsupported `additionalProperties` in Structured Output Schema:** `AllocationItem.scope` and `DecisionMetricItem.scope` were typed as `dict[str, str]`, causing Pydantic to emit `"additionalProperties": {"type": "string"}` in `$defs`. Gemini Developer API rejects `additionalProperties` when passed to `response_schema`/`response_json_schema`, breaking the repair turn.
2. **Draft JSON Syntax Errors & High Output Token Load:** During unguided tool-loop final turns, Gemini had to hand-transcribe up to 16 nested `decision_metrics_json` objects (2,795 output tokens + 1,297 thinking tokens = 4,092 tokens in `case_12`, and 1,481 + 2,611 = 4,092 tokens in `case_01`), producing syntax errors (`Expecting ',' delimiter`) before hitting the broken repair schema.
3. **Bloated & Duplicated Tool Payloads:** `get_ad_performance` returned both a verbose `deliveries` array (with full nested `funnel_reports`, `outcome_report`, `secondary_report`) and a duplicate `candidates` array (`38,341 bytes` on `case_12`). `get_creative_details` also dumped all `video_segment_metrics` by default (`13,079 bytes` on `case_12`).

## 2. Files Changed

- **Modified:**
  - `code/models/schemas.py` — Added `ScopeRef` (`scope_id: str`, supporting `["scope_id"]` / `.get()`), replaced `dict[str, str]` in `AllocationItem` and `DecisionMetricItem`, and added Gemini-compatible `ModelDecisionResponse` (`to_campaign_plan(bundle)` deterministically hydrates `decision_metrics_json` from Phase 1 evidence).
  - `code/models/__init__.py` — Exported `ScopeRef`, `ModelDecisionResponse`, and helper models.
  - `code/agent/llm_provider.py` — Added `finish_reason` to `LLMResponse`.
  - `code/agent/gemini_provider.py` — Added `strip_unsupported_schema_keywords()`, `build_gemini_response_schema()`, `response_json_schema` usage, and `finish_reason` capture.
  - `code/agent/__init__.py` — Exported schema helpers.
  - `code/agent/tool_registry.py` — Compacted `get_ad_performance`, `get_case_scopes`, `get_ad_limits_and_capacity`, `get_ab_tests`, `get_creative_details`, and `get_peer_benchmarks`, and added on-demand `get_delivery_details` drill-down tool.
  - `code/agent/tracer.py` — Added explicit `decision_source` (`"gemini"` vs `"deterministic_fallback"`).
  - `code/agent/marketing_agent.py` — Switched model output target to compact `ModelDecisionResponse` (while retaining backward compatibility with `CampaignPlanOutput`), added `json.JSONDecoder.raw_decode` extraction, explicit `MAX_TOKENS` truncation detection, intra-case duplicate tool-call deduplication, concise repair prompts with `response_schema=ModelDecisionResponse`, and explicit `decision_source` marking.
  - `code/tests/test_phase2_agent.py` — Added tests for Gemini schema compatibility, `ModelDecisionResponse` conversion with nullable fields, malformed/truncated JSON repair & repair failure, duplicate tool deduplication, and payload reduction + `get_delivery_details` drill-down.
- **Created:**
  - `code/tests/run_single_live_case.py` — Prepared single-case live Gemini end-to-end verification script (not auto-executed).
  - `code/PHASE2_1_REPORT.md`

## 3. Tool Payload Size Before vs. After

Measured on real dataset cases (`case_01` and `case_12`):

| Tool | `case_01` Before | `case_01` After | Reduction | `case_12` Before | `case_12` After | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `get_ad_performance` | 9,618 B | **3,047 B** | -68.3% | 38,341 B | **12,285 B** | -68.0% |
| `get_creative_details` | 2,796 B | **934 B** | -66.6% | 13,079 B | **1,774 B** | -86.4% |
| `get_ab_tests` | 3,265 B | **2,010 B** | -38.4% | 61 B | **61 B** | 0.0% |
| `get_peer_benchmarks` | 7,687 B | **5,921 B** | -23.0% | 98 B | **98 B** | 0.0% |
| `get_case_scopes` | 617 B | **537 B** | -13.0% | 1,254 B | **1,120 B** | -10.7% |

All required IDs, metrics, reporting/effective dates, metric statuses, caps, and source references are preserved, and raw delivery/funnel/video segment records remain accessible via `get_delivery_details` and `get_creative_details(..., include_video_segments=True)`.

## 4. Tests & Results (No Live API Calls Made)

- `python -m unittest discover -s code/tests -v`: **18 / 18 passed** (`OK` in `4.685s`) — 10 Phase 1 tests + 8 Phase 2/2.1 mocked tests.
- `python -m code.tests.validate_samples`: **270 / 270** decision metric items matched, **37 / 37** budget reconciliations passed, **37 / 37** baseline allocations matched.
- `python -m py_compile code/tests/run_single_live_case.py`: Passed.

## 5. Live End-to-End Test Status & Remaining Limitations

- **Live end-to-end test completed?** **No.** Per Section F, live calls were **not** executed automatically because the Free Tier daily quota (`20` requests/day for `gemini-3.8-flash`) was exhausted during the earlier 5-case run (`429 RESOURCE_EXHAUSTED` with `retryDelay: ~2h5m`), and the Gemini Developer API does not expose a non-consuming quota-status endpoint.
- **Prepared test:** `python -u -m code.tests.run_single_live_case` is ready to run on approval once quota resets or a billed API key is provided.
- **Remaining limitation for 500-case scale:** On a 20 requests/day Free Tier key, running 500 cases requires upgrading to a paid Tier-1+ key (and even with Tier-1+, the current multi-turn loop averages ~3–5 calls per case).
