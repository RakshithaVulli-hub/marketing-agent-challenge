"""Tool-using Gemini marketing budget allocation agent."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError

from code.models import (
    CampaignPlanOutput,
    CaseEvidenceBundle,
    MarketingRequest,
    ModelDecisionResponse,
)
from code.tools import EvidenceRetriever

from .llm_provider import (
    LLMError,
    LLMMessage,
    LLMProvider,
    LLMToolResult,
)
from .media_inspector import MediaInspector
from .tool_registry import CaseToolRuntime, canonicalize_tool_signature
from .tracer import AgentCaseTrace, AgentTracer, ToolCallTrace
from .validator import PlanValidator, build_safe_fallback


_SYSTEM_INSTRUCTION = """You are an evidence-driven marketing budget allocation agent.
Core cutoff-safe evidence (campaign brief, scopes, candidate performance, active limits, A/B tests, creatives/video segments, and the deterministic baseline) is PRELOADED in the prompt.

CRITICAL RULES:
1. Do NOT re-fetch already preloaded evidence. Use optional tools ONLY when genuinely required:
   - get_peer_benchmarks: only if the question references peer/competitor ads.
   - get_delivery_details: only if raw impressions/clicks/starts or funnel_reports are needed.
   - inspect_creative_media: only when visual image/video details affect the recommendation.
   - validate_proposed_allocation: only if proposing a NON-EMPTY allocation different from deterministic_baseline (never pass []).
   If multiple on-demand tools are needed, call them together in ONE turn.
2. Respect the as_of cutoff enforced by the evidence layer. Cite only source_ids present in the evidence.
3. Only fund candidates with is_fundable=true (eligible=true, ad_source="campaign", confirmed primary & secondary metrics passing operator <= or >= and limit, positive cap).
4. Never treat pending/null outcomes or secondary rates as zero. If pending or settling after decision_deadline, it cannot justify funding today.
5. Never exceed scope.max_spend_usd (shared across ads in the same scope), ad_limits.max_spend_usd, remaining_capacity, or budget_usd. Leave unsupported spend in unallocated_budget_usd (do NOT subtract proposed test costs).
6. Respect objective rules:
   - cost_per_outcome: minimize spend / qualifying_outcomes.
   - net_value: maximize contribution minus spend (and incentive_cost_usd per outcome). Check active_ad_limits.reason or the question for unit values if outcome_value_usd is empty.
   - max_confirmed_outcomes: maximize confirmed outcomes (or floored whole outcomes for complete blocks).
   - If full-budget / complete-block alternatives are requested, book at most one complete block and leave unallocated if net value <= 0.
7. For A/B tests: do not pool multi-delivery arms if is_poolable=false; credit a single element only when changed_element isolates it; do not confuse proposed tests (status="proposed", comparison_id=null) with analyzed tests (status="analyzed").
8. Output ONLY a single COMPACT JSON object (no markdown, no indentation) with keys:
   case_id, allocations ([{ad_variant_id, scope_id, allocation_usd}]), unallocated_budget_usd, evaluated_pairs ([{ad_variant_id, scope_id}]), creative_recommendations, comparisons, evidence_refs ([{source_id, detail}]), rationale."""


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract a JSON object from raw model text, handling fences and surrounding prose."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```\s*$", "", text)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    idx = text.find("{")
    while idx != -1:
        try:
            obj, _ = decoder.raw_decode(text, idx)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        idx = text.find("{", idx + 1)
    raise ValueError("Response text did not contain a valid JSON object.")


def _parse_plan_payload(
    *,
    candidate_parsed: Any,
    candidate_text: str | None,
    bundle: CaseEvidenceBundle,
) -> CampaignPlanOutput:
    """Parse either simplified ModelDecisionResponse or full CampaignPlanOutput."""
    if isinstance(candidate_parsed, CampaignPlanOutput):
        return candidate_parsed
    if isinstance(candidate_parsed, ModelDecisionResponse):
        return candidate_parsed.to_campaign_plan(bundle)

    if isinstance(candidate_parsed, dict):
        obj = candidate_parsed
    elif candidate_text:
        obj = _extract_json_object(candidate_text)
    else:
        raise ValueError("Model completed without producing final JSON.")

    if "allocations_json" in obj:
        return CampaignPlanOutput.model_validate(obj)
    model_resp = ModelDecisionResponse.model_validate(obj)
    return model_resp.to_campaign_plan(bundle)


def _summarize_tool_result(result: dict[str, Any]) -> str:
    keys = list(result.keys())
    raw = json.dumps(result, ensure_ascii=False)
    return f"keys={keys}, bytes={len(raw)}"


class MarketingDecisionAgent:
    """Orchestrates preloaded evidence, on-demand tools, structured output, repair, and fallback."""

    def __init__(
        self,
        *,
        retriever: EvidenceRetriever,
        provider: LLMProvider | None,
        media_inspector: MediaInspector | None = None,
        tracer: AgentTracer | None = None,
        max_tool_turns: int = 5,
        max_repair_turns: int = 2,
    ) -> None:
        self.retriever = retriever
        self.provider = provider
        self.media_inspector = media_inspector or MediaInspector(
            dataset_dir=retriever.dataset_dir,
            provider=provider,
        )
        self.tracer = tracer or AgentTracer()
        self.max_tool_turns = max_tool_turns
        self.max_repair_turns = max_repair_turns

    def run_case(
        self, request: MarketingRequest
    ) -> tuple[CampaignPlanOutput, AgentCaseTrace]:
        """Run the optimized tool-using agent pipeline for one marketing request."""
        runtime = CaseToolRuntime(
            retriever=self.retriever,
            request=request,
            media_inspector=self.media_inspector,
        )
        provider_name = self.provider.provider_name if self.provider else "none"
        model_name = self.provider.model_name if self.provider else "none"

        initial_bundle = runtime.build_initial_evidence_bundle()
        trace = AgentCaseTrace(
            case_id=request.case_id,
            campaign_id=request.campaign_id,
            as_of=request.as_of,
            provider=provider_name,
            model=model_name,
            started_at=AgentTracer.utc_now_iso(),
            preloaded_evidence_keys=sorted(initial_bundle.keys()),
            evidence_refs_retrieved=sorted(runtime.retrieved_source_ids),
        )

        if self.provider is None:
            reason = "No LLM provider configured."
            trace.errors_and_retries.append(reason)
            trace.fallback_used = True
            trace.decision_source = "deterministic_fallback"
            plan = build_safe_fallback(runtime, reason)
            trace.final_decision = plan.to_csv_row()
            trace.finished_at = AgentTracer.utc_now_iso()
            self.tracer.save_trace(trace)
            return plan, trace

        compact_evidence_json = json.dumps(
            initial_bundle, ensure_ascii=False, separators=(",", ":")
        )
        user_prompt = (
            f"Marketing request {request.case_id} ({request.campaign_id}):\n"
            f"- as_of: {request.as_of} | deadline: {request.decision_deadline} | budget_usd: {request.budget_usd}\n"
            f"- objective: {request.objective.value} | success_event: {request.success_event}\n"
            f"- outcome_value_usd: {request.outcome_value_usd} | incentive_cost_usd: {request.incentive_cost_usd}\n"
            f"- secondary: {request.secondary_metric} {request.secondary_operator.value} {request.secondary_limit_pct}%\n"
            f"- Question: {request.question}\n\n"
            f"PRELOADED_EVIDENCE:\n{compact_evidence_json}\n\n"
            "If on-demand tools (media/peers/funnel details/non-empty validation) are needed, call them together; "
            "otherwise output ONLY the compact ModelDecisionResponse JSON immediately."
        )
        messages: list[LLMMessage] = [LLMMessage(role="user", text=user_prompt)]
        tool_specs = runtime.on_demand_tool_specs()
        seen_tool_calls: dict[str, dict[str, Any]] = {}

        final_plan: CampaignPlanOutput | None = None
        last_error: str | None = None

        try:
            last_response_text: str | None = None
            last_parsed_obj: Any = None
            last_finish_reason: str | None = None

            for turn in range(1, self.max_tool_turns + 1):
                active_tools = tool_specs if tool_specs else None
                resp = self.provider.generate(
                    messages,
                    system_instruction=_SYSTEM_INSTRUCTION,
                    tools=active_tools,
                    response_schema=(ModelDecisionResponse if not active_tools else None),
                )
                trace.add_usage(resp.usage)
                trace.llm_interactions.append(
                    {
                        "turn": turn,
                        "phase": "tool_loop",
                        "tool_calls": [tc.name for tc in resp.tool_calls],
                        "has_text": bool(resp.text),
                        "finish_reason": resp.finish_reason,
                    }
                )

                if resp.tool_calls:
                    messages.append(
                        LLMMessage(
                            role="assistant",
                            text=resp.text,
                            tool_calls=resp.tool_calls,
                            raw_content=resp.raw_content,
                        )
                    )
                    tool_results: list[LLMToolResult] = []
                    for tc in resp.tool_calls:
                        sig = canonicalize_tool_signature(tc.name, tc.arguments)
                        if sig in seen_tool_calls:
                            trace.deduplicated_or_blocked_calls.append(
                                f"turn={turn}:duplicate:{sig}"
                            )
                            res = {
                                "duplicate_call_note": (
                                    f"Identical {tc.name} call already returned earlier; reuse prior result."
                                )
                            }
                        else:
                            res = runtime.execute(tc.name, tc.arguments)
                            if res.get("rejected_exploratory_probe"):
                                trace.deduplicated_or_blocked_calls.append(
                                    f"turn={turn}:empty_validation_blocked"
                                )
                            else:
                                seen_tool_calls[sig] = res
                        trace.tools_called.append(
                            ToolCallTrace(
                                turn=turn,
                                name=tc.name,
                                arguments=tc.arguments,
                                result_summary=_summarize_tool_result(res),
                            )
                        )
                        tool_results.append(
                            LLMToolResult(
                                name=tc.name,
                                response={"result": res},
                                call_id=tc.call_id,
                            )
                        )
                    messages.append(LLMMessage(role="tool", tool_results=tool_results))
                    continue

                last_response_text = resp.text
                last_parsed_obj = resp.parsed
                last_finish_reason = resp.finish_reason
                messages.append(
                    LLMMessage(
                        role="assistant",
                        text=resp.text,
                        raw_content=resp.raw_content,
                    )
                )
                break

            for mu in runtime.tool_usages:
                trace.add_usage(mu)

            candidate_text = last_response_text
            candidate_parsed = last_parsed_obj
            candidate_finish = last_finish_reason

            for repair_idx in range(self.max_repair_turns + 1):
                try:
                    parsed_plan = _parse_plan_payload(
                        candidate_parsed=candidate_parsed,
                        candidate_text=candidate_text,
                        bundle=runtime.bundle,
                    )
                    vreport = PlanValidator.validate(parsed_plan, runtime)
                    trace.validation_results.append(
                        {
                            "attempt": repair_idx,
                            "is_valid": vreport.is_valid,
                            "errors": vreport.errors,
                            "warnings": vreport.warnings,
                        }
                    )
                    if vreport.is_valid:
                        final_plan = parsed_plan
                        break
                    last_error = "; ".join(vreport.errors)
                except (ValueError, ValidationError, json.JSONDecodeError) as exc:
                    trunc_note = (
                        f" (finish_reason={candidate_finish})"
                        if candidate_finish and "MAX_TOKENS" in candidate_finish.upper()
                        else ""
                    )
                    last_error = f"Schema/JSON parse error{trunc_note}: {exc}"
                    trace.validation_results.append(
                        {
                            "attempt": repair_idx,
                            "is_valid": False,
                            "errors": [last_error],
                            "warnings": [],
                        }
                    )

                trace.errors_and_retries.append(
                    f"Repair attempt {repair_idx + 1}: {last_error}"
                )
                if repair_idx >= self.max_repair_turns:
                    break

                concise_err = last_error[:400]
                repair_prompt = (
                    f"Previous JSON failed ({concise_err}). "
                    "Return valid compact JSON matching the schema using the retrieved evidence."
                )
                messages.append(LLMMessage(role="user", text=repair_prompt))
                repair_resp = self.provider.generate(
                    messages,
                    system_instruction=_SYSTEM_INSTRUCTION,
                    tools=None,
                    response_schema=ModelDecisionResponse,
                )
                trace.add_usage(repair_resp.usage)
                trace.llm_interactions.append(
                    {
                        "turn": f"repair_{repair_idx + 1}",
                        "phase": "repair",
                        "has_text": bool(repair_resp.text),
                        "has_parsed": repair_resp.parsed is not None,
                        "finish_reason": repair_resp.finish_reason,
                    }
                )
                candidate_text = repair_resp.text
                candidate_parsed = repair_resp.parsed
                candidate_finish = repair_resp.finish_reason
                messages.append(
                    LLMMessage(
                        role="assistant",
                        text=repair_resp.text,
                        raw_content=repair_resp.raw_content,
                    )
                )

        except LLMError as exc:
            last_error = f"LLM provider failure: {exc}"
            trace.errors_and_retries.append(last_error)

        if final_plan is None:
            trace.fallback_used = True
            trace.decision_source = "deterministic_fallback"
            final_plan = build_safe_fallback(
                runtime, last_error or "Unknown validation or tool-loop failure."
            )
        else:
            trace.fallback_used = False
            trace.decision_source = "gemini"

        trace.final_decision = final_plan.to_csv_row()
        trace.finished_at = AgentTracer.utc_now_iso()
        self.tracer.save_trace(trace)
        return final_plan, trace
