"""Phase 2 unit tests for Gemini provider, tools, validator, repair, fallback, and traces."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from code.agent import (
    AgentTracer,
    CaseToolRuntime,
    GeminiProvider,
    LLMAuthError,
    LLMError,
    LLMMessage,
    LLMProvider,
    LLMRateLimitError,
    LLMResponse,
    LLMTimeoutError,
    LLMToolCall,
    LLMToolSpec,
    LLMUsage,
    MarketingDecisionAgent,
    MediaInspector,
    PlanValidator,
    create_llm_provider,
)
from code.models import (
    AllocationItem,
    CampaignPlanOutput,
    ComparisonItem,
    CreativeRecommendationItem,
    DecisionMetricItem,
    EvidenceRefItem,
    MarketingRequest,
    MetricStatus,
    ObjectiveType,
    PrimaryMetricResult,
    SecondaryMetricResult,
    SecondaryOperator,
)
from code.tests.test_evidence_engine import _create_synthetic_dataset
from code.tools import EvidenceRetriever
from code.utils import AppConfig


class _ScriptedMockProvider(LLMProvider):
    """Scripted mock provider simulating multi-turn tool calls, repairs, and media inspection."""

    provider_name = "mock-gemini"

    def __init__(
        self,
        responses: list[LLMResponse | Exception],
        media_response: LLMResponse | Exception | None = None,
    ) -> None:
        self.model_name = "gemini-2.5-pro-mock"
        self._responses = list(responses)
        self._media_response = media_response
        self.calls: list[dict] = []
        self.media_calls: list[list[Path]] = []

    def generate(
        self,
        messages: list[LLMMessage],
        *,
        system_instruction: str | None = None,
        tools: list[LLMToolSpec] | None = None,
        response_schema=None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "num_messages": len(messages),
                "has_tools": bool(tools),
                "has_schema": response_schema is not None,
            }
        )
        if not self._responses:
            raise AssertionError("Mock provider ran out of scripted responses.")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    def inspect_media(
        self,
        prompt: str,
        media_paths: list[Path],
        *,
        system_instruction: str | None = None,
        model_override: str | None = None,
    ) -> LLMResponse:
        self.media_calls.append(list(media_paths))
        if isinstance(self._media_response, Exception):
            raise self._media_response
        if self._media_response is not None:
            return self._media_response
        return LLMResponse(
            text="Observed two product slides and a Shop CTA button.",
            usage=LLMUsage(
                model="gemini-2.5-flash-mock",
                provider=self.provider_name,
                input_tokens=120,
                output_tokens=20,
                total_tokens=140,
                latency_ms=15.0,
                estimated_cost_usd=0.000086,
            ),
        )


def _make_request(as_of: str = "2026-05-12", budget: float = 100.0) -> MarketingRequest:
    return MarketingRequest(
        case_id="case_t1",
        campaign_id="campaign_99",
        question="Allocate budget across eligible audiences and inspect creative.",
        as_of=as_of,
        decision_deadline="2026-05-14",
        budget_usd=budget,
        objective=ObjectiveType.COST_PER_OUTCOME,
        success_event="paid_order",
        secondary_metric="return_rate",
        secondary_operator=SecondaryOperator.LTE,
        secondary_limit_pct=8.0,
    )


def _valid_plan_dict(case_id: str = "case_t1") -> dict:
    return {
        "case_id": case_id,
        "allocations_json": [
            {"ad_variant_id": "ad_c", "scope": {"scope_id": "sc_1"}, "allocation_usd": 75}
        ],
        "unallocated_budget_usd": 25,
        "decision_metrics_json": [
            {
                "ad_variant_id": "ad_c",
                "scope": {"scope_id": "sc_1"},
                "spend_usd": 60.0,
                "qualifying_outcomes": 10,
                "primary": {
                    "name": "cost_per_outcome",
                    "value": 6.0,
                    "unit": "USD",
                    "status": "confirmed",
                },
                "secondary": {
                    "name": "return_rate",
                    "value": 5.0,
                    "unit": "percent",
                    "status": "confirmed",
                    "operator": "<=",
                    "limit": 8.0,
                    "meets_limit": True,
                },
            },
            {
                "ad_variant_id": "ad_v",
                "scope": {"scope_id": "sc_1"},
                "spend_usd": 50.0,
                "qualifying_outcomes": 10,
                "primary": {
                    "name": "cost_per_outcome",
                    "value": 5.0,
                    "unit": "USD",
                    "status": "partial_window",
                },
                "secondary": {
                    "name": "return_rate",
                    "value": 0.0,
                    "unit": "percent",
                    "status": "confirmed",
                    "operator": "<=",
                    "limit": 8.0,
                    "meets_limit": True,
                },
            },
        ],
        "creative_recommendations_json": [
            {
                "ad_variant_id": "ad_c",
                "element": "carousel order",
                "proposed_change": "Lead with slide 1.",
                "source_id": "ad_c",
            }
        ],
        "comparisons_json": [
            {
                "status": "analyzed",
                "comparison_id": "ab_1",
                "arms": ["arm_01", "arm_02"],
                "varied": ["video vs carousel"],
                "held_fixed": ["audience"],
                "finding": "ad_c is confirmed at $6/order with 5% returns; ad_v outcome window is partial.",
            }
        ],
        "evidence_refs_json": [
            {"source_id": "case_t1", "detail": "$100 budget and 8% max return rate"},
            {"source_id": "sc_1", "detail": "Eligible scope"},
            {"source_id": "or_2", "detail": "10 confirmed outcomes"},
            {"source_id": "sr_2", "detail": "1 return out of 20 (5%)"},
            {"source_id": "lim_1", "detail": "Capped at $75"},
        ],
        "rationale": "Fund ad_c in sc_1 up to its $75 cap; leave $25 unallocated because ad_v has only a partial-window outcome.",
    }


class TestPhase2Agent(unittest.TestCase):
    """Automated tests for Phase 2 using mocked google-genai responses."""

    def setUp(self) -> None:
        self._tmp = tempfile.mkdtemp()
        self.tmp_path = Path(self._tmp)
        self.ds_dir = _create_synthetic_dataset(self.tmp_path)
        self.retriever = EvidenceRetriever(self.ds_dir)
        self.trace_dir = self.tmp_path / "traces"

    def tearDown(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_provider_configuration_and_missing_api_key(self) -> None:
        with patch.dict(
            os.environ,
            {"LLM_PROVIDER": "gemini", "LLM_MODEL": "gemini-3.8-flash", "GEMINI_API_KEY": ""},
            clear=False,
        ):
            cfg = AppConfig.from_env(self.tmp_path)
            provider = create_llm_provider(cfg)
            self.assertIsInstance(provider, GeminiProvider)
            self.assertEqual(provider.model_name, "gemini-3.8-flash")
            self.assertEqual(provider.multimodal_model, "gemini-3.8-flash")
            with self.assertRaises(LLMAuthError):
                provider.generate([LLMMessage(role="user", text="hi")])

        from code.agent import estimate_cost_usd
        self.assertIsNotNone(estimate_cost_usd("gemini-3.8-flash", 1000, 500))
        self.assertIsNone(estimate_cost_usd("unknown-model-xyz", 1000, 500))

    def test_gemini_sdk_client_integration_and_retries(self) -> None:
        from google.genai import errors

        calls = {"n": 0}

        class _FakeModels:
            def generate_content(self, *, model, contents, config):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise errors.APIError(429, {"error": {"message": "RESOURCE_EXHAUSTED"}})
                return SimpleNamespace(
                    text='{"ok": true}',
                    function_calls=[],
                    parsed=None,
                    candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[]))],
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=100,
                        candidates_token_count=25,
                        thoughts_token_count=5,
                        total_token_count=130,
                    ),
                )

        provider = GeminiProvider(
            api_key="dummy-nonsecret-key-for-mock",
            model="gemini-2.5-pro",
            max_retries=2,
            base_backoff_seconds=0.001,
            client_factory=lambda key, timeout: SimpleNamespace(models=_FakeModels()),
        )
        resp = provider.generate([LLMMessage(role="user", text="hello")])
        self.assertEqual(calls["n"], 2)
        self.assertEqual(resp.text, '{"ok": true}')
        self.assertEqual(resp.usage.input_tokens, 100)
        self.assertEqual(resp.usage.total_tokens, 130)
        self.assertIsNotNone(resp.usage.estimated_cost_usd)

        # Auth errors (401) must fail fast without retrying
        class _AuthFailModels:
            def generate_content(self, *, model, contents, config):
                raise errors.APIError(401, {"error": {"message": "API key invalid"}})

        bad_provider = GeminiProvider(
            api_key="dummy",
            base_backoff_seconds=0.001,
            client_factory=lambda key, timeout: SimpleNamespace(models=_AuthFailModels()),
        )
        with self.assertRaises(LLMAuthError):
            bad_provider.generate([LLMMessage(role="user", text="hello")])

        # Rate limit exhaustion raises LLMRateLimitError
        class _RateFailModels:
            def generate_content(self, *, model, contents, config):
                raise errors.APIError(429, {"error": {"message": "RESOURCE_EXHAUSTED"}})

        rl_provider = GeminiProvider(
            api_key="dummy",
            max_retries=1,
            base_backoff_seconds=0.001,
            client_factory=lambda key, timeout: SimpleNamespace(models=_RateFailModels()),
        )
        with self.assertRaises(LLMRateLimitError):
            rl_provider.generate([LLMMessage(role="user", text="hello")])

        # Timeout exhaustion raises LLMTimeoutError
        class _TimeoutModels:
            def generate_content(self, *, model, contents, config):
                raise TimeoutError("timed out")

        to_provider = GeminiProvider(
            api_key="dummy",
            max_retries=1,
            base_backoff_seconds=0.001,
            client_factory=lambda key, timeout: SimpleNamespace(models=_TimeoutModels()),
        )
        with self.assertRaises(LLMTimeoutError):
            to_provider.generate([LLMMessage(role="user", text="hello")])

    def test_multi_turn_tool_loop_media_cache_and_trace(self) -> None:
        usage_turn = LLMUsage(
            model="gemini-2.5-pro-mock",
            provider="mock-gemini",
            input_tokens=200,
            output_tokens=60,
            total_tokens=260,
            latency_ms=25.0,
            estimated_cost_usd=0.00085,
        )
        mock_provider = _ScriptedMockProvider(
            responses=[
                LLMResponse(
                    text=None,
                    tool_calls=[
                        LLMToolCall(name="get_campaign_brief", arguments={}),
                        LLMToolCall(name="get_ad_performance", arguments={}),
                        LLMToolCall(
                            name="inspect_creative_media",
                            arguments={"ad_id": "ad_c", "focus_question": "Check slides"},
                        ),
                    ],
                    usage=usage_turn,
                ),
                LLMResponse(
                    text=None,
                    tool_calls=[
                        LLMToolCall(
                            name="validate_proposed_allocation",
                            arguments={
                                "allocations": [
                                    {"ad_variant_id": "ad_c", "scope_id": "sc_1", "allocation_usd": 75}
                                ]
                            },
                        )
                    ],
                    usage=usage_turn,
                ),
                LLMResponse(
                    text=json.dumps(_valid_plan_dict()),
                    usage=usage_turn,
                ),
            ]
        )
        cache_file = self.trace_dir / "media_cache.json"
        inspector = MediaInspector(
            dataset_dir=self.ds_dir, provider=mock_provider, cache_path=cache_file
        )
        agent = MarketingDecisionAgent(
            retriever=self.retriever,
            provider=mock_provider,
            media_inspector=inspector,
            tracer=AgentTracer(self.trace_dir),
        )
        plan, trace = agent.run_case(_make_request())
        self.assertFalse(trace.fallback_used)
        self.assertEqual(len(trace.tools_called), 4)
        self.assertEqual(plan.allocations_json[0].allocation_usd, 75)
        self.assertEqual(plan.unallocated_budget_usd, 25)
        self.assertTrue((self.trace_dir / "case_t1.json").is_file())
        self.assertTrue((self.trace_dir / "agent_traces.jsonl").is_file())
        self.assertEqual(trace.total_model_calls, 4)  # 3 generate + 1 media inspect

        # Verify media cache hits on second inspect_ad without another provider call
        ad_c = self.retriever.get_ads_by_ids(["ad_c"])["ad_c"]
        obs2, usage2 = inspector.inspect_ad(ad_c, "Check slides")
        self.assertTrue(obs2["cached"])
        self.assertIsNone(usage2)
        self.assertEqual(len(mock_provider.media_calls), 1)

        # Verify compact single-line CSV serialization
        csv_row = plan.to_csv_row()
        self.assertNotIn("\n", csv_row["allocations_json"])
        self.assertIsInstance(json.loads(csv_row["decision_metrics_json"]), list)

    def test_validator_catches_leakage_caps_pending_and_fabrications(self) -> None:
        # Run at 2026-05-10 where sr_1 is pending (numerator=None) and lim_2 (120) is future-effective!
        req_early = _make_request(as_of="2026-05-10", budget=100.0)
        runtime = CaseToolRuntime(retriever=self.retriever, request=req_early)

        # Post-cutoff source IDs must NOT be in retrieved_source_ids
        self.assertNotIn("or_3", runtime.retrieved_source_ids)
        self.assertNotIn("sr_2", runtime.retrieved_source_ids)
        self.assertNotIn("lim_2", runtime.retrieved_source_ids)
        self.assertNotIn("d_future", runtime.retrieved_source_ids)
        self.assertNotIn("ab_future", runtime.retrieved_source_ids)
        self.assertNotIn("vs_f", runtime.retrieved_source_ids)

        bad_plan = CampaignPlanOutput(
            case_id="case_t1",
            allocations_json=[
                # sc_2 is ineligible, ad_c is pending at 2026-05-10, 90 > cap 75
                AllocationItem(ad_variant_id="ad_c", scope={"scope_id": "sc_2"}, allocation_usd=90)
            ],
            unallocated_budget_usd=20,  # 90 + 20 != 100
            decision_metrics_json=[
                DecisionMetricItem(
                    ad_variant_id="ad_c",
                    scope={"scope_id": "sc_1"},
                    primary=PrimaryMetricResult(
                        name="cost_per_outcome", value=6.0, unit="USD", status=MetricStatus.CONFIRMED
                    ),
                    secondary=SecondaryMetricResult(
                        name="return_rate",
                        value=0.0,  # Treating pending as 0!
                        unit="percent",
                        status=MetricStatus.PENDING,
                        operator="<=",
                        limit=8.0,
                        meets_limit=True,  # Invalid when pending!
                    ),
                )
            ],
            creative_recommendations_json=[
                CreativeRecommendationItem(
                    ad_variant_id="ad_fake",
                    element="headline",
                    proposed_change="Change it",
                    source_id="vs_f",  # post-cutoff!
                )
            ],
            comparisons_json=[
                ComparisonItem(
                    status="analyzed",
                    comparison_id="ab_future",  # post-cutoff!
                    arms=["arm_01", "arm_02"],
                    varied=["x"],
                    held_fixed=["y"],
                )
            ],
            evidence_refs_json=[
                EvidenceRefItem(source_id="sr_2", detail="leaked future report"),
                EvidenceRefItem(source_id="fake_id", detail="fabricated"),
            ],
            rationale="Invalid test plan.",
        )
        vrep = PlanValidator.validate(bad_plan, runtime)
        self.assertFalse(vrep.is_valid)
        joined = "\n".join(vrep.errors)
        self.assertIn("ineligible", joined)
        self.assertIn("Budget mismatch", joined)
        self.assertIn("must be null when status=pending", joined)
        self.assertIn("ab_future", joined)
        self.assertIn("ad_fake", joined)
        self.assertIn("sr_2", joined)
        self.assertIn("fake_id", joined)

    def test_controlled_repair_and_safe_fallback(self) -> None:
        # Case 1: Bad JSON on turn 1 -> repaired on turn 2
        broken = _valid_plan_dict()
        broken["unallocated_budget_usd"] = 999  # triggers budget mismatch repair
        provider_repair = _ScriptedMockProvider(
            responses=[
                LLMResponse(text=json.dumps(broken)),
                LLMResponse(text=json.dumps(_valid_plan_dict())),
            ]
        )
        agent_repair = MarketingDecisionAgent(
            retriever=self.retriever,
            provider=provider_repair,
            tracer=AgentTracer(self.trace_dir),
        )
        plan, trace = agent_repair.run_case(_make_request())
        self.assertFalse(trace.fallback_used)
        self.assertEqual(plan.unallocated_budget_usd, 25)
        self.assertEqual(len(trace.errors_and_retries), 1)

        # Case 2: Repeated provider error / unrepairable output -> safe fallback
        provider_fail = _ScriptedMockProvider(
            responses=[LLMError("Simulated outage")]
        )
        agent_fb = MarketingDecisionAgent(
            retriever=self.retriever,
            provider=provider_fail,
            tracer=AgentTracer(self.trace_dir),
        )
        fb_plan, fb_trace = agent_fb.run_case(_make_request())
        self.assertTrue(fb_trace.fallback_used)
        self.assertEqual(fb_plan.allocations_json[0].ad_variant_id, "ad_c")
        self.assertEqual(fb_plan.allocations_json[0].allocation_usd, 75)
        self.assertEqual(fb_plan.unallocated_budget_usd, 25)

        # Case 3: Missing provider / missing key -> safe fallback + media unavailable limitation
        agent_nokey = MarketingDecisionAgent(
            retriever=self.retriever,
            provider=None,
            tracer=AgentTracer(self.trace_dir),
        )
        nk_plan, nk_trace = agent_nokey.run_case(_make_request())
        self.assertTrue(nk_trace.fallback_used)
        self.assertEqual(nk_plan.unallocated_budget_usd, 25)

        inspector_nokey = MediaInspector(dataset_dir=self.ds_dir, provider=None)
        ad_c = self.retriever.get_ads_by_ids(["ad_c"])["ad_c"]
        obs, _ = inspector_nokey.inspect_ad(ad_c)
        self.assertEqual(obs["status"], "unavailable")
        self.assertIn("limitation", obs)

    def test_gemini_schema_compatibility_and_model_decision_conversion(self) -> None:
        from google.genai import _transformers as tr
        from code.agent import build_gemini_response_schema
        from code.models import ModelDecisionResponse

        def _find_forbidden(obj, path="$"):
            hits = []
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if k in ("additionalProperties", "$schema"):
                        hits.append(f"{path}.{k}")
                    hits.extend(_find_forbidden(v, f"{path}.{k}"))
            elif isinstance(obj, list):
                for idx, item in enumerate(obj):
                    hits.extend(_find_forbidden(item, f"{path}[{idx}]"))
            return hits

        self.assertEqual(_find_forbidden(CampaignPlanOutput.model_json_schema()), [])
        self.assertEqual(_find_forbidden(ModelDecisionResponse.model_json_schema()), [])
        self.assertEqual(_find_forbidden(build_gemini_response_schema(ModelDecisionResponse)), [])
        self.assertIsNone(tr.t_schema(None, CampaignPlanOutput).additional_properties)
        self.assertIsNone(tr.t_schema(None, ModelDecisionResponse).additional_properties)

        # Verify ModelDecisionResponse -> CampaignPlanOutput hydration preserves nulls & ScopeRef
        req_early = _make_request(as_of="2026-05-10", budget=100.0)
        runtime = CaseToolRuntime(retriever=self.retriever, request=req_early)
        model_payload = {
            "case_id": "case_t1",
            "allocations": [],
            "unallocated_budget_usd": 100.0,
            "evaluated_pairs": [{"ad_variant_id": "ad_c", "scope_id": "sc_1"}],
            "creative_recommendations": [],
            "comparisons": [
                {
                    "status": "proposed",
                    "comparison_id": None,
                    "arms": ["A", "B"],
                    "varied": ["copy"],
                    "held_fixed": ["audience"],
                    "decision_rule": "Switch if cheaper.",
                }
            ],
            "evidence_refs": [
                {"source_id": "case_t1", "detail": "$100 budget"},
                {"source_id": "sr_1", "detail": "Pending return rate"},
            ],
            "rationale": "Secondary metric is pending at cutoff; hold spend.",
        }
        plan = ModelDecisionResponse.model_validate(model_payload).to_campaign_plan(runtime.bundle)
        self.assertTrue(PlanValidator.validate(plan, runtime).is_valid)
        csv_row = plan.to_csv_row()
        dm_parsed = json.loads(csv_row["decision_metrics_json"])
        self.assertEqual(dm_parsed[0]["scope"], {"scope_id": "sc_1"})
        self.assertEqual(dm_parsed[0]["secondary"]["status"], "pending")
        self.assertIsNone(dm_parsed[0]["secondary"]["value"])
        self.assertIsNone(dm_parsed[0]["secondary"]["meets_limit"])
        comp_parsed = json.loads(csv_row["comparisons_json"])
        self.assertIsNone(comp_parsed[0]["comparison_id"])

    def test_malformed_truncated_json_repair_and_duplicate_tool_dedup(self) -> None:
        # Malformed/truncated JSON with finish_reason=MAX_TOKENS triggers concise repair using ModelDecisionResponse
        valid_model_resp = {
            "case_id": "case_t1",
            "allocations": [
                {"ad_variant_id": "ad_c", "scope_id": "sc_1", "allocation_usd": 75.0}
            ],
            "unallocated_budget_usd": 25.0,
            "evaluated_pairs": [
                {"ad_variant_id": "ad_c", "scope_id": "sc_1"},
                {"ad_variant_id": "ad_v", "scope_id": "sc_1"},
            ],
            "creative_recommendations": [],
            "comparisons": [],
            "evidence_refs": [
                {"source_id": "case_t1", "detail": "$100 budget"},
                {"source_id": "lim_1", "detail": "$75 cap"},
            ],
            "rationale": "Fund ad_c up to $75 cap; leave $25 unallocated.",
        }
        provider = _ScriptedMockProvider(
            responses=[
                LLMResponse(
                    text=None,
                    tool_calls=[
                        LLMToolCall(name="get_ad_performance", arguments={}),
                        LLMToolCall(name="get_ad_performance", arguments={}),  # duplicate!
                    ],
                ),
                LLMResponse(
                    text='{"case_id": "case_t1", "allocations": [{"ad_variant_id": "ad_c"',
                    finish_reason="FinishReason.MAX_TOKENS",
                ),
                LLMResponse(
                    text=f"Here is the repaired JSON:\n```json\n{json.dumps(valid_model_resp)}\n``` trailing text",
                ),
            ]
        )
        agent = MarketingDecisionAgent(
            retriever=self.retriever,
            provider=provider,
            tracer=AgentTracer(self.trace_dir),
            max_repair_turns=1,
        )
        plan, trace = agent.run_case(_make_request())
        self.assertFalse(trace.fallback_used)
        self.assertEqual(trace.decision_source, "gemini")
        self.assertEqual(plan.allocations_json[0].allocation_usd, 75)
        self.assertEqual(plan.unallocated_budget_usd, 25)
        self.assertIn("MAX_TOKENS", trace.errors_and_retries[0])
        # Second identical get_ad_performance was deduplicated
        self.assertIn("duplicate_call_note", trace.tools_called[1].result_summary)
        # Repair turn requested schema
        self.assertTrue(provider.calls[-1]["has_schema"])

        # Repair failure falls back safely and marks decision_source=deterministic_fallback
        provider_unrepairable = _ScriptedMockProvider(
            responses=[
                LLMResponse(text="not json at all"),
                LLMResponse(text="{broken"),
            ]
        )
        agent_fb = MarketingDecisionAgent(
            retriever=self.retriever,
            provider=provider_unrepairable,
            tracer=AgentTracer(self.trace_dir),
            max_repair_turns=1,
        )
        fb_plan, fb_trace = agent_fb.run_case(_make_request())
        self.assertTrue(fb_trace.fallback_used)
        self.assertEqual(fb_trace.decision_source, "deterministic_fallback")
        self.assertEqual(fb_plan.allocations_json[0].allocation_usd, 75)

    def test_tool_payload_reduction_and_detail_drilldown(self) -> None:
        from code.tools import load_marketing_requests

        cfg = AppConfig.from_env()
        real_ret = EvidenceRetriever(cfg.dataset_dir)
        sample_reqs = {
            r.case_id: r
            for r in load_marketing_requests(cfg.dataset_dir / "sample_marketing_requests.csv")
        }
        # Test payload reduction on multi-scope/multi-ad case (16 candidates) without hardcoding answers
        multi_case = next(
            r for r in sample_reqs.values()
            if len(real_ret.get_case_scopes(r.case_id)) >= 4
        )
        rt = CaseToolRuntime(retriever=real_ret, request=multi_case)
        perf = rt.execute("get_ad_performance", {})
        perf_bytes = len(json.dumps(perf))
        self.assertLess(perf_bytes, 15000)
        self.assertNotIn("deliveries", perf)
        self.assertGreaterEqual(len(perf["candidates"]), 8)
        for cand in perf["candidates"]:
            self.assertIn("ad_id", cand)
            self.assertIn("scope_id", cand)
            self.assertIn("primary", cand)
            self.assertIn("secondary", cand)
            self.assertIn("delivery_ids", cand)

        # Drill-down tool returns full raw deliveries & funnel reports on demand
        first_did = perf["candidates"][0]["delivery_ids"][0]
        details = rt.execute("get_delivery_details", {"delivery_ids": [first_did]})
        self.assertEqual(len(details["deliveries"]), 1)
        self.assertEqual(details["deliveries"][0]["delivery"]["delivery_id"], first_did)
        self.assertIn("outcome_reports", details["deliveries"][0])

        # Creative details compact by default, full segments on demand
        cr_compact = rt.execute("get_creative_details", {})
        self.assertLess(len(json.dumps(cr_compact)), 4000)
        ad0 = cr_compact["ads"][0]["ad_id"]
        cr_full = rt.execute(
            "get_creative_details", {"ad_ids": [ad0], "include_video_segments": True}
        )
        self.assertIn("video_segments_by_delivery", cr_full)

    def test_phase22_preloaded_bundle_single_turn_and_tool_filtering(self) -> None:
        runtime = CaseToolRuntime(retriever=self.retriever, request=_make_request())
        initial = runtime.build_initial_evidence_bundle()
        for expected_key in (
            "campaign_brief",
            "scopes",
            "performance_candidates",
            "creatives",
            "deterministic_baseline",
            "active_ad_limits",
            "ab_tests",
            "video_segments_by_delivery",
        ):
            self.assertIn(expected_key, initial)

        on_demand_names = {s.name for s in runtime.on_demand_tool_specs()}
        # Preloaded discovery tools must not be exposed on demand
        for preloaded in (
            "get_campaign_brief",
            "get_case_scopes",
            "get_ad_performance",
            "get_ad_limits_and_capacity",
            "get_ab_tests",
            "get_creative_details",
        ):
            self.assertNotIn(preloaded, on_demand_names)

        # Single-turn completion using preloaded evidence (1 model call, 0 tool turns)
        usage1 = LLMUsage(
            model="gemini-3.8-flash",
            provider="mock-gemini",
            input_tokens=1500,
            output_tokens=220,
            total_tokens=1720,
            latency_ms=42.0,
            estimated_cost_usd=0.00195,
        )
        valid_model_resp = {
            "case_id": "case_t1",
            "allocations": [
                {"ad_variant_id": "ad_c", "scope_id": "sc_1", "allocation_usd": 75.0}
            ],
            "unallocated_budget_usd": 25.0,
            "evaluated_pairs": [
                {"ad_variant_id": "ad_c", "scope_id": "sc_1"},
                {"ad_variant_id": "ad_v", "scope_id": "sc_1"},
            ],
            "creative_recommendations": [],
            "comparisons": [],
            "evidence_refs": [
                {"source_id": "case_t1", "detail": "$100 budget"},
                {"source_id": "lim_1", "detail": "$75 cap"},
            ],
            "rationale": "Fund ad_c up to $75 cap using preloaded evidence.",
        }
        provider = _ScriptedMockProvider(
            responses=[LLMResponse(text=json.dumps(valid_model_resp), usage=usage1)]
        )
        agent = MarketingDecisionAgent(
            retriever=self.retriever,
            provider=provider,
            tracer=AgentTracer(self.trace_dir),
        )
        plan, trace = agent.run_case(_make_request())
        self.assertFalse(trace.fallback_used)
        self.assertEqual(trace.decision_source, "gemini")
        self.assertEqual(trace.total_model_calls, 1)
        self.assertEqual(trace.total_input_tokens, 1500)
        self.assertEqual(trace.total_output_tokens, 220)
        self.assertEqual(trace.total_latency_ms, 42.0)
        self.assertAlmostEqual(trace.estimated_cost_usd, 0.00195)
        self.assertTrue(trace.validation_results[0]["is_valid"])
        self.assertIn("performance_candidates", trace.preloaded_evidence_keys)
        self.assertEqual(plan.allocations_json[0].allocation_usd, 75)

    def test_phase22_blocks_empty_validation_and_reordered_duplicates(self) -> None:
        from code.agent import canonicalize_tool_signature

        # Schema requires minItems >= 1
        runtime = CaseToolRuntime(retriever=self.retriever, request=_make_request())
        val_spec = next(
            s for s in runtime.on_demand_tool_specs()
            if s.name == "validate_proposed_allocation"
        )
        self.assertEqual(val_spec.parameters_json_schema["properties"]["allocations"]["minItems"], 1)

        # Direct empty validation probe is rejected without leaking baseline
        empty_res = runtime.execute("validate_proposed_allocation", {"allocations": []})
        self.assertFalse(empty_res["valid"])
        self.assertTrue(empty_res["rejected_exploratory_probe"])
        self.assertNotIn("deterministic_baseline", empty_res)

        # Reordered identical allocations canonicalize to same signature
        sig_a = canonicalize_tool_signature(
            "validate_proposed_allocation",
            {
                "allocations": [
                    {"ad_variant_id": "ad_c", "scope_id": "sc_1", "allocation_usd": 50},
                    {"ad_variant_id": "ad_v", "scope_id": "sc_2", "allocation_usd": 25},
                ]
            },
        )
        sig_b = canonicalize_tool_signature(
            "validate_proposed_allocation",
            {
                "allocations": [
                    {"scope_id": "sc_2", "allocation_usd": 25.0, "ad_variant_id": "ad_v"},
                    {"scope_id": "sc_1", "ad_variant_id": "ad_c", "allocation_usd": 50.0},
                ]
            },
        )
        self.assertEqual(sig_a, sig_b)

        # Agent blocks empty validation and deduplicates identical validation call
        valid_model_resp = {
            "case_id": "case_t1",
            "allocations": [
                {"ad_variant_id": "ad_c", "scope_id": "sc_1", "allocation_usd": 75.0}
            ],
            "unallocated_budget_usd": 25.0,
            "evaluated_pairs": [{"ad_variant_id": "ad_c", "scope_id": "sc_1"}],
            "creative_recommendations": [],
            "comparisons": [],
            "evidence_refs": [
                {"source_id": "case_t1", "detail": "$100 budget"},
                {"source_id": "lim_1", "detail": "$75 cap"},
            ],
            "rationale": "Fund ad_c up to $75.",
        }
        provider = _ScriptedMockProvider(
            responses=[
                LLMResponse(
                    text=None,
                    tool_calls=[
                        LLMToolCall(name="validate_proposed_allocation", arguments={"allocations": []}),
                        LLMToolCall(
                            name="validate_proposed_allocation",
                            arguments={"allocations": [{"ad_variant_id": "ad_c", "scope_id": "sc_1", "allocation_usd": 75}]},
                        ),
                        LLMToolCall(
                            name="validate_proposed_allocation",
                            arguments={"allocations": [{"scope_id": "sc_1", "allocation_usd": 75.0, "ad_variant_id": "ad_c"}]},
                        ),
                    ],
                ),
                LLMResponse(text=json.dumps(valid_model_resp)),
            ]
        )
        agent = MarketingDecisionAgent(
            retriever=self.retriever,
            provider=provider,
            tracer=AgentTracer(self.trace_dir),
        )
        plan, trace = agent.run_case(_make_request())
        self.assertFalse(trace.fallback_used)
        self.assertEqual(len(trace.deduplicated_or_blocked_calls), 2)
        self.assertTrue(any("empty_validation_blocked" in x for x in trace.deduplicated_or_blocked_calls))
        self.assertTrue(any("duplicate:" in x for x in trace.deduplicated_or_blocked_calls))
        self.assertEqual(plan.allocations_json[0].allocation_usd, 75)


if __name__ == "__main__":
    unittest.main()
