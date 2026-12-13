# Phase 2 Technical Report: Gemini-Powered Marketing Decision Agent

## 1. Architecture Implemented

Phase 2 builds a modular, provider-isolated, tool-using marketing decision agent on top of the verified Phase 1 deterministic evidence engine:

1. **Provider Abstraction (`code/agent/llm_provider.py`):**
   - Defines `LLMProvider`, `LLMMessage`, `LLMToolSpec`, `LLMToolCall`, `LLMToolResult`, `LLMUsage`, `LLMResponse`, and a typed error hierarchy (`LLMAuthError`, `LLMRateLimitError`, `LLMTimeoutError`, `LLMInvalidResponseError`, `LLMError`).
   - Isolates all agent orchestration, tool loops, and tracing from SDK-specific imports so other LLM providers can be added without modifying the agent.
   - Includes `estimate_cost_usd` using configurable per-1M-token rates (returning `None` for unrecognized models).

2. **Google Gemini Provider (`code/agent/gemini_provider.py`):**
   - Uses the official **`google-genai` SDK (`2.33.0`)** via `genai.Client`, `types.GenerateContentConfig`, `types.FunctionDeclaration`, `types.Tool`, and `types.Part.from_bytes`.
   - Reads `GEMINI_API_KEY`, `LLM_PROVIDER`, `LLM_MODEL`, `LLM_MULTIMODAL_MODEL`, `LLM_TEMPERATURE`, and `LLM_MAX_TOKENS` from environment variables / `.env` via `AppConfig` (never hardcoded or logged).
   - Implements exponential-backoff retries with jitter for transient rate limits (`429` / `RESOURCE_EXHAUSTED`) and `5xx`/timeouts, fast failure on `401`/`403` auth errors, and usage/latency telemetry from `response.usage_metadata`.

3. **Narrowly-Scoped Cutoff-Enforced Tools (`code/agent/tool_registry.py`):**
   - `CaseToolRuntime` binds a single `MarketingRequest` (`case_id` and `as_of`) at initialization so the LLM can never alter `as_of` or query SQLite directly.
   - Exposes 9 JSON-schema tools backed strictly by Phase 1's `EvidenceRetriever` and `metrics_engine`:
     - `get_campaign_brief`: Campaign goal, qualifying outcome rule, budget/deadline context, and parsed request constraints.
     - `get_case_scopes`: Eligible and ineligible scopes with audience/channel/language/spend-cap details.
     - `get_ad_performance`: Cutoff-filtered deliveries, qualifying outcomes, funnel counts, secondary metrics, status classifications, and `CandidateEvaluation` summaries.
     - `get_ad_limits_and_capacity`: Active `ad_limits` (`reported_on <= as_of AND effective_on <= as_of`), `remaining_capacity`, and raw `reason` (signed contribution terms, test prices, stock notes).
     - `get_ab_tests`: Completed A/B tests visible by `as_of`, arm deliveries, `changed_element`, `held_fixed`, `is_poolable` flags, and per-arm metrics.
     - `get_peer_benchmarks`: Cutoff-filtered peer creatives (`ad_source='peer'`) and performance for comparability analysis.
     - `get_creative_details`: Copy, CTA, media types/paths (including `\n`-split carousels), and `video_segment_metrics` (`timestamp_label`, `retention_pct`, `cta_clicks_per_100_starts`).
     - `inspect_creative_media`: On-demand cached multimodal inspection via `MediaInspector`.
     - `validate_proposed_allocation`: Deterministic verifier for eligibility, shared per-scope caps, ad-limit caps, secondary limits, and budget reconciliation, returning the deterministic baseline reference.

4. **Cached Multimodal Media Inspector (`code/agent/media_inspector.py`):**
   - Validates paths inside `dataset_dir`, inspects images/carousels (`.jpg`) and videos (`.mp4`) on demand via `Part.from_bytes` (all 88 media files are `<= 3.78 MB`, well within Gemini's `20 MB` inline limit), and caches results by `(ad_id, media_files, normalized_question)`.
   - Degrades gracefully when no provider/API key is configured or media inspection errors occur, returning `status="unavailable"` with an explicit limitation note.

5. **Validation, Controlled Repair & Safe Fallback (`code/agent/validator.py` & `code/agent/marketing_agent.py`):**
   - `MarketingDecisionAgent.run_case` runs a multi-turn tool-calling loop (`max_tool_turns=8`), parses `CampaignPlanOutput`, and runs `PlanValidator.validate`.
   - `PlanValidator` checks `case_id`, fundability (`eligible == 1`, `ad_source == 'campaign'`, confirmed metrics, secondary operator pass), shared per-scope and per-ad caps, `allocations + unallocated == budget_usd`, exact correspondence of `decision_metrics_json` (blocking `pending` -> `0` conflation), `comparisons_json` IDs, `creative_recommendations_json` IDs, and `evidence_refs_json` `source_id` membership in cutoff-valid `retrieved_source_ids`.
   - Invalid outputs enter up to 2 controlled repair turns using `response_schema=CampaignPlanOutput`. If API errors occur or repair fails, `build_safe_fallback` emits a deterministic, constraint-verified `CampaignPlanOutput` backed by Phase 1 tools.

6. **Trace & Usage Logging (`code/agent/tracer.py`):**
   - Records `AgentCaseTrace` per case (`<trace_dir>/<case_id>.json` and append-only `agent_traces.jsonl`) capturing tool calls, retrieved IDs, LLM interactions, validation outcomes, errors/retries, `fallback_used`, token counts, latency, and estimated cost—without logging API keys.

## 2. Files Created & Modified

- **Created:**
  - `code/agent/llm_provider.py`
  - `code/agent/gemini_provider.py`
  - `code/agent/media_inspector.py`
  - `code/agent/tool_registry.py`
  - `code/agent/validator.py`
  - `code/agent/tracer.py`
  - `code/agent/marketing_agent.py`
  - `code/tests/test_phase2_agent.py`
  - `code/tests/run_phase2_sample_check.py`
  - `code/PHASE2_REPORT.md`
- **Modified:**
  - `code/agent/__init__.py` (exported Phase 2 public symbols)
  - `code/models/schemas.py` (`CampaignPlanOutput.to_csv_row` updated to exclude internal helper fields `settles_on` and `settles_before_deadline` from serialized `decision_metrics_json`, matching `output_json.md` and `sample_output.csv`)
  - `log.txt` (appended Phase 2 turn entry; earlier entries preserved)

## 3. Media Inspection Capabilities & Limitations

- **Supported:** Single images (`.jpg`/`.png`/`.webp`), multi-image newline-separated carousels (3–8 `.jpg` frames passed together), and inline `.mp4` videos (`<= 20 MB`; max dataset `.mp4` is `3,775,385` bytes).
- **Limitations:** `ffmpeg` and `cv2` are not installed locally, so video inspection relies on Gemini's native multimodal `.mp4` support combined with structured `video_segment_metrics` timestamps. When `GEMINI_API_KEY` is absent or a provider call fails, media inspection returns `status="unavailable"` and the agent relies on `ad_copy`, `cta`, and `video_segment_metrics`.

## 4. Tests Executed & Results

- **Phase 1 + Phase 2 Unit Tests (`python -m unittest discover -s code/tests -v`):** **15 / 15 passed** (`OK` in `3.107s`):
  - All 10 Phase 1 deterministic tests passed unchanged.
  - All 5 Phase 2 mocked-SDK test suites passed: provider config & missing key (`LLMAuthError`), `google-genai` SDK client & retry/rate-limit/timeout/401 handling, multi-turn tool loop + media cache + trace + CSV serialization, `PlanValidator` rejection of post-`as_of` leakage / ineligible scopes / cap violations / `pending->0` / fabricated IDs, and controlled repair + safe fallback.
- **Phase 1 37-Sample Validation (`python -m code.tests.validate_samples`):** **270 / 270** decision metric items matched, **37 / 37** budget reconciliations passed, **37 / 37** baseline allocations matched.
- **Controlled Phase 2 Sample Check (`python -m code.tests.run_phase2_sample_check`):**
  - `GEMINI_API_KEY` is **not set** in the current environment, so **no live Gemini API calls were executed**.
  - Verified trace generation, `PlanValidator` checks, and safe-fallback behavior across 5 dynamically selected diverse sample requests (`cost_per_outcome`, `net_value`, `max_confirmed_outcomes`, `>=` secondary operator, and `budget_usd == 0`): **5 / 5 valid (`valid=True`), 5 / 5 matched reference allocations, 0 API errors/crashes**.
  - Manual inspection of `code/traces/phase2_sample_check/case_01.json` caught and fixed two internal helper fields (`settles_on`, `settles_before_deadline`) that had leaked into serialized `decision_metrics_json`.

## 5. Known Issues & Risks

- **Live Gemini testing pending API key:** End-to-end live Gemini tool calling, structured JSON output formatting, multimodal `.mp4`/`.jpg` accuracy, and actual token/cost telemetry have not been exercised against the live Gemini API yet because `GEMINI_API_KEY` is not set.
- **Prompted nuanced prose & creative/test fields:** In fallback mode (without live Gemini), `creative_recommendations_json` and `comparisons_json` remain `[]` and `rationale` states the deterministic fallback note; live Gemini runs are required to populate creative edits, A/B findings, proposed test designs, and question-specific sensitivity calculations.

## 6. Next Steps for Phase 3

1. Configure `GEMINI_API_KEY` in `code/.env` (excluded from version control and `code.zip`) and run `python -m code.tests.run_phase2_sample_check` live on the representative sample subset, inspecting traces for reasoning quality, media citations, and token efficiency.
2. Implement the independent trace-auditing evaluator in `code/evaluation/main.py` covering Evidence, Reasoning, and Decision rubrics across all cases.
3. Validate the full agent + evaluator loop on the 37 sample requests, then run the 500 scored requests via `code/main.py` to generate `output.csv`, `code/evaluation/evaluation.md`, and `code/evaluation/usage_report.md`.
