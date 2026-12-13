# Gemini Model Configuration & Verification Report

## 1. Configuration Updates

Updated provider and model configuration across the project while preserving `code/.env` and keeping `GEMINI_API_KEY` unprinted and unlogged:

- `LLM_PROVIDER=gemini`
- `LLM_MODEL=gemini-3.8-flash`
- `LLM_MULTIMODAL_MODEL=gemini-3.8-flash`
- Updated files: `code/.env` (values updated in place; `GEMINI_API_KEY` preserved), `code/.env.example`, `code/utils/config.py`, `code/agent/gemini_provider.py` (constructor defaults, `max_output_tokens=8192`, non-thought text extraction from `candidate.content.parts`), `code/agent/llm_provider.py`, `code/tests/test_phase2_agent.py`, and `code/tests/run_phase2_sample_check.py`.

Verified configuration resolution (`AppConfig.from_env()` -> `create_llm_provider()`):
- `provider=gemini`, `text_model=gemini-3.8-flash`, `multimodal_model=gemini-3.8-flash`, `api_key_loaded=True`.

## 2. Pricing Configuration (`code/agent/llm_provider.py`)

Added verified Google Gemini API pricing for `gemini-3.8-flash`:
- **Introductory API rate (through 2026-12-31):** `$0.75` per 1M input tokens; `$3.75` per 1M output tokens (including thinking tokens).
- **Scheduled standard rate (effective 2027-01-01):** `$1.50` / `$7.50` per 1M tokens (documented in code comments).
- **Unknown models:** `estimate_cost_usd()` returns `None` rather than guessing rates.

## 3. Automated Unit Tests

Command: `python -m unittest discover -s code/tests -v`
- **Result:** **15 / 15 passed** (`OK` in `3.201s`), covering all 10 Phase 1 deterministic tests and 5 Phase 2 mocked-Gemini tests (including `gemini-3.8-flash` config resolution and unknown-model `None` pricing check).

## 4. Live Gemini Smoke Test (Text + Multimodal)

Executed live against `gemini-3.8-flash` (`2026-12-13`):

| Check | Result | Input Tokens | Output Tokens | Thoughts Tokens | Total Tokens | Latency (ms) | Est. Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Text smoke (`Reply with exactly OK.`) | `'OK'` (Success) | 6 | 1 | 65 | 72 | 33,892.49 | `$0.000252` |
| Multimodal image smoke (Amul `.jpg`) | Accurate parlour description (Success) | 1,084 | 25 | 261 | 1,370 | 12,228.80 | `$0.0018855` |

*(Note: An initial smoke attempt with `max_output_tokens=16` failed because `gemini-3.8-flash` consumed all 16 tokens in thinking; updating default `max_output_tokens` to `8192` resolved this.)*

## 5. Controlled Live Test on 5 Representative Sample Requests

Command: `python -u -m code.tests.run_phase2_sample_check` (500 scored requests **not** run; dataset files **untouched**).

| Case ID | Objective / Feature | Live Gemini Execution | Final Output Mode | Valid (`PlanValidator`) | Alloc Matches Sample Ref | Model Calls | Input Tokens | Output+Thought Tokens | Total Tokens | Latency (ms) | Est. Cost (USD) | Observed Errors |
| --- | --- | --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `case_01` | `cost_per_outcome`, `<=`, A/B + `.mp4` video | **Yes** (10 tools incl. `.mp4` inspection; proposed exact allocation) | **Deterministic Fallback** | True | True | 7 | 53,006 | 7,344 | 60,350 | 146,837.52 | `$0.0672945` | JSON syntax error in draft -> repair turn hit `additionalProperties` error in Gemini Developer API |
| `case_12` | `net_value`, `<=`, multi-scope | **Yes** (9 tools; proposed exact allocation) | **Deterministic Fallback** | True | True | 4 | 65,989 | 7,047 | 73,036 | 89,223.43 | `$0.075918` | Media inspect hit 429 quota; draft JSON syntax error -> repair turn hit `additionalProperties` error |
| `case_03` | `max_confirmed_outcomes`, `<=` | **No** (429 Free Tier daily quota exhausted) | **Deterministic Fallback** | True | True | 0 | 0 | 0 | 0 | 0.00 | `null` | `429 RESOURCE_EXHAUSTED` (Free Tier 20 requests/day limit reached) |
| `case_11` | `cost_per_outcome`, `>=` | **No** (429 Free Tier daily quota exhausted) | **Deterministic Fallback** | True | True | 0 | 0 | 0 | 0 | 0.00 | `null` | `429 RESOURCE_EXHAUSTED` (Free Tier 20 requests/day limit reached) |
| `case_34` | `cost_per_outcome`, `budget=0` | **No** (429 Free Tier daily quota exhausted) | **Deterministic Fallback** | True | True | 0 | 0 | 0 | 0 | 0.00 | `null` | `429 RESOURCE_EXHAUSTED` (Free Tier 20 requests/day limit reached) |
| **Total** | **5 cases** | **2 live tool runs / 3 quota-blocked** | **5 / 5 Safe Fallback** | **5 / 5** | **5 / 5** | **11** | **118,995** | **14,391** | **133,386** | **236,060.95** | **`$0.143212`** | — |

## 6. Key Findings & Required Fixes Before Phase 3 / Full Run

1. **Structured Output Schema (`additionalProperties` in Repair Turn):** In `code/models/schemas.py`, `scope: dict[str, str]` causes Pydantic's JSON Schema to emit `"additionalProperties": {"type": "string"}`, which Gemini Developer API rejects when `response_schema=CampaignPlanOutput` is passed (`additionalProperties is only supported in Gemini Enterprise Agent Platform mode`). Replacing `dict[str, str]` with an explicit `ScopeRef` model (or passing `response_json_schema` with `additionalProperties` stripped / `response_mime_type="application/json"` without schema) will fix repair-turn and final-turn JSON generation.
2. **Free Tier Quota Bottleneck (20 Requests/Day):** The active `GEMINI_API_KEY` has a Free Tier daily quota of **20 requests/day** for `gemini-3.8-flash`. Multi-turn tool loops (4–7 calls/case) hit this cap after 2 cases. Running 500 scored requests with live Gemini will require either a billed Tier-1+ API key or batching/pre-loading evidence into 1–2 calls per case.
3. **Token Payload Optimization:** `get_ad_performance` returned ~38 KB on `case_12` due to verbose nested delivery + funnel + candidate fields, driving ~60k–73k tokens per case. Trimming redundant fields and pre-bundling compact summaries will reduce tokens and latency significantly.
