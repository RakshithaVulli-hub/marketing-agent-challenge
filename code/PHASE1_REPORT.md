# Phase 1 Technical Report: Environment Setup & Deterministic Evidence Engine

## 1. Scope & Architecture

Phase 1 delivers the deterministic, read-only, cutoff-enforcing evidence retrieval and metric computation layer inside `code/`:

- `code/models/schemas.py`: Pydantic v2 domain models (`MarketingRequest`, `CampaignBrief`, `CaseScope`, `AdCreative`, `DeliveryRecord`, `OutcomeReport`, `SecondaryReport`, `AdLimit`, `AbTestComparison`, `VideoSegmentMetric`, `PeerBenchmark`, `CaseEvidenceBundle`) and output-contract models (`CampaignPlanOutput`, `to_csv_row()`).
- `code/utils/`:
  - `config.py`: Provider-agnostic configuration (`LLM_PROVIDER`, `LLM_MODEL`, `LLM_MULTIMODAL_MODEL`, API key lookup, and path resolution) via environment variables and optional `.env`.
  - `dates.py`: ISO-8601 date comparison and arithmetic helpers.
  - `text_parsers.py`: General English regex parsers for optional commercial terms (per-outcome contribution, per-ad dollar terms, full-block requirements, and test floor/setup/timing specs) without referencing any specific IDs or brands.
- `code/tools/`:
  - `db_connection.py`: Strictly read-only SQLite connections (`?mode=ro` URI mode) and typed CSV request loading.
  - `brief_loader.py`: Dynamic markdown brief indexer keyed by `campaign_XX` parsed from `dataset/campaign_briefs/*.md`.
  - `evidence_retriever.py`: Parameterized SQLite retrieval for all 10 evidence types with `as_of` cutoff filtering enforced in SQL.
  - `metrics_engine.py`: Metric calculations, 5-state status classification (`confirmed`, `pending`, `unavailable`, `partial_window`, `projected`), secondary operator checks (`<=`, `>=`), shared scope + ad-limit cap enforcement, A/B pooling safety checks, objective computations (`cost_per_outcome`, `net_value`, `max_confirmed_outcomes`), and a deterministic baseline allocator.

## 2. Key Implementation Choices

1. **SQL-Level Temporal Isolation:** All time-indexed tables enforce cutoff dates directly inside parameterized SQL queries (`delivery_date <= ?`, `reported_on <= ?`, and for `ad_limits` both `reported_on <= ? AND effective_on <= ?`). Post-cutoff records are never materialized into Python objects.
2. **Latest Snapshot Selection:** Queries order reports ascending by `reported_on` and `report_id` (and `effective_on` for `ad_limits`), selecting the latest snapshot visible at `as_of` so superseded provisional/pending snapshots are replaced cleanly when settled by cutoff, and post-cutoff settlements remain invisible.
3. **Shared Scope Cap Enforcement:** Validation against the 37 sample requests revealed that `case_scopes.max_spend_usd` acts as a shared ceiling across all funded variants within a `scope_id`, while `ad_limits.max_spend_usd` caps a specific `(scope_id, ad_id)` pair. `allocate_budget_deterministically` tracks remaining budget per `scope_id` in addition to per-`(scope_id, ad_id)` limits.
4. **Exact Fraction Secondary Checks:** Secondary limit checks evaluate `(numerator * 100.0) / denominator` against `secondary_limit_pct` before rounding for display, preventing rounding boundary errors while preserving `null` for pending/unavailable reports and `0.0` for confirmed zeros.
5. **Multimodal Carousel Support:** `ads.media_path` values are split on newlines (`\n`) and validated inside `dataset/`, classifying ads accurately into `text_only`, `image`, `carousel`, or `video`.
6. **A/B Pooling Safety:** Multi-delivery A/B arms are flagged via `is_poolable` based on `assignment_method` indicators so non-disjoint or audience-expanded arms are never blindly summed.

## 3. Limitations & Phase 2/3 Dependencies

- **Natural-language nuance & test/creative synthesis:** The deterministic engine computes metrics, constraints, and baseline allocations, but does *not* generate `creative_recommendations_json`, `comparisons_json` narratives/test feasibility prose, `evidence_refs_json`, or `rationale`, nor does it handle bespoke question overrides outside standard commercial/block phrasing—these require the Phase 2 LLM tool-using agent.
- **Per-unit `net_value` terms in `ad_limits.reason` vs. `question`:** General regex parsers cover standard dollar-term phrasing observed in briefs/questions/limits; the Phase 2 LLM agent will inspect raw `question` and `ad_limits.reason` text to verify edge-case commercial terms and `remaining_capacity` constraints.
- **Media pixel/frame inspection:** Phase 1 verifies media file existence and types; visual inspection of `.jpg` carousels and `.mp4` frames (note `ffmpeg` and `cv2` are not installed locally) will be handled in Phase 2 via multimodal LLM calls or an added video frame extractor.
- **LLM SDK installation:** `openai`, `anthropic`, `google-genai`, and `python-dotenv` are declared in `code/requirements.txt` and will be installed when configuring the chosen provider in Phase 2.

## 4. Test & Validation Results

- **Unit Test Suite (`python -m unittest discover -s code/tests -v`):** **10 / 10 passed** (`OK`). Covers read-only SQLite write blocking, SQL `as_of` cutoffs across all time-indexed tables (including two-date `ad_limits`), carousel/video path parsing, all 5 metric statuses, `<=` and `>=` secondary operators, confirmed `0` vs. pending `null`, `net_value` & floored block projections, shared scope cap enforcement, non-poolable A/B arm flagging, and real-dataset smoke test.
- **37-Sample Validation (`python -m code.tests.validate_samples`):**
  - Sample requests evaluated: **37 / 37**
  - Decision metric items matched (`primary` + `secondary` names, values, statuses, `meets_limit`): **270 / 270**
  - Budget reconciliation passed (`sum(allocations) + unallocated == budget_usd`): **37 / 37**
  - Deterministic baseline allocations exact match against `sample_output.csv`: **37 / 37**

## 5. Readiness Assessment

The deterministic evidence engine is verified, self-contained, and **ready for Phase 2 LLM agent integration**.
