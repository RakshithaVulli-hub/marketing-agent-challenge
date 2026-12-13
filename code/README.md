# HackerRank Orchestrate · December 2026 Solution

Evidence-driven, tool-using marketing budget allocation agent and independent evaluator for **Are the Campaigns Working?**.

## Project Layout

- `main.py` — End-to-end runner producing root `output.csv`, per-case execution traces (`traces/scored_run/`), and `evaluation/usage_report.md`.
- `tools/` — Read-only SQLite evidence retriever (`?mode=ro`) enforcing `as_of` cutoffs in SQL (`delivery_date`, `reported_on`, `effective_on`), dynamic campaign brief loader, and deterministic metric/status/objective engine (`cost_per_outcome`, `net_value`, `max_confirmed_outcomes`).
- `agent/` — Provider-isolated `LLMProvider` + `GeminiProvider` (`google-genai`), preloaded initial evidence bundler + on-demand `CaseToolRuntime`, cached `MediaInspector`, `PlanValidator`, deterministic safe fallback (`build_safe_fallback`), and `AgentTracer`.
- `models/` — Pydantic v2 schemas for requests, SQLite records, Gemini-compatible `ModelDecisionResponse`, and `CampaignPlanOutput` CSV serialization.
- `evaluation/` — Independent evaluator (`evaluation/main.py`) generating per-case verdicts (`evaluation/evaluation.md`) and token/cost report (`evaluation/usage_report.md`).
- `tests/` — Unit tests (`test_evidence_engine.py`, `test_phase2_agent.py`), 37-sample validation (`validate_samples.py`), and single-case live check (`run_single_live_case.py`).

## Setup

```bash
python -m pip install -r code/requirements.txt
cp code/.env.example code/.env   # Optional: add GEMINI_API_KEY for live Gemini mode
```

Run commands from the repository root (with `dataset/` present at `./dataset/`):

### Reproduce `output.csv`

- **Deterministic constraint-verified mode (zero external API calls, 100% reproducible):**
  ```bash
  python code/main.py --offline
  ```
- **Live Gemini mode (requires `GEMINI_API_KEY` with sufficient quota):**
  ```bash
  python code/main.py
  ```

### Run Independent Evaluator & Tests

```bash
python code/evaluation/main.py
python -m unittest discover -s code/tests -v
python -m code.tests.validate_samples
```

## How Comparisons Are Used

1. `EvidenceRetriever.get_ab_tests` filters `ab_tests` by `reported_on <= as_of` and joins each arm's deliveries and outcome/secondary reports.
2. Multi-delivery arms are inspected via `assignment_method` for roster deduplication and disjointness (`is_poolable`); expanded-audience, overlapping-household, or unlinked replay arms are flagged so counts are never blindly pooled.
3. In live LLM mode, `changed_element` and `held_fixed` are checked to distinguish isolated creative effects from confounded multi-variable tests (`status="analyzed"`), while follow-up test proposals use `status="proposed"` and `comparison_id=null` with `available_for_test_usd = unallocated_budget_usd`.
4. In `--offline` deterministic fallback mode, `comparisons_json` and `creative_recommendations_json` are left as `[]` rather than fabricating LLM prose.

## How the Evaluator Reviews Decisions

`code/evaluation/main.py` independently audits every row of `output.csv` and its trace against raw `dataset/` SQLite databases:
- **Evidence:** Directly queries SQLite for any IDs with `delivery_date > as_of`, `reported_on > as_of`, or `effective_on > as_of`, verifying zero post-cutoff leakage and confirming all cited `source_id`s exist in valid case records.
- **Reasoning:** Recomputes primary and secondary metrics, operators (`<=` / `>=`), and statuses (`confirmed`, `pending`, `unavailable`, `partial_window`, `projected`), verifying `pending`/`unavailable` values remain `null` and are never treated as `0`.
- **Decision:** Verifies `eligible == 1`, `ad_source == 'campaign'`, secondary limit satisfaction, shared per-`scope_id` caps, per-`(ad, scope)` `ad_limits` caps, `remaining_capacity`, `sum(allocations) + unallocated == budget_usd`, and objective alignment.

## Model Costs & Nondeterminism

- **Submitted `output.csv` run (`--offline`):** Executed in deterministic fallback mode to avoid the Free Tier `20` requests/day Gemini API quota limit (`0` model calls, `0` tokens, `$0.00` runtime API cost, 100% deterministic and reproducible).
- **Live Gemini mode (`gemini-3.8-flash`):** Configured at `temperature=0.0` (verified introductory pricing `$0.75 / 1M` input tokens and `$3.75 / 1M` output+thinking tokens through 2026-12-31). Live LLM tool ordering and prose remain slightly nondeterministic across API runs, though `PlanValidator` enforces deterministic math, cap, cutoff, and schema invariants.
