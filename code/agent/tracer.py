"""Execution trace and token/cost recorder for agent runs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .llm_provider import LLMUsage


@dataclass
class ToolCallTrace:
    """Recorded tool call within one case execution."""

    turn: int
    name: str
    arguments: dict[str, Any]
    result_summary: str


@dataclass
class AgentCaseTrace:
    """Complete execution trace for one marketing request."""

    case_id: str
    campaign_id: str
    as_of: str
    provider: str
    model: str
    started_at: str
    finished_at: str = ""
    preloaded_evidence_keys: list[str] = field(default_factory=list)
    tools_called: list[ToolCallTrace] = field(default_factory=list)
    deduplicated_or_blocked_calls: list[str] = field(default_factory=list)
    evidence_refs_retrieved: list[str] = field(default_factory=list)
    llm_interactions: list[dict[str, Any]] = field(default_factory=list)
    validation_results: list[dict[str, Any]] = field(default_factory=list)
    final_decision: dict[str, Any] = field(default_factory=dict)
    errors_and_retries: list[str] = field(default_factory=list)
    fallback_used: bool = False
    decision_source: str = "gemini"  # gemini | deterministic_fallback
    usages: list[dict[str, Any]] = field(default_factory=list)
    total_model_calls: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    total_latency_ms: float = 0.0
    estimated_cost_usd: float | None = None

    def add_usage(self, usage: LLMUsage | None) -> None:
        if usage is None:
            return
        self.total_model_calls += 1
        self.usages.append(asdict(usage))
        if usage.input_tokens is not None:
            self.total_input_tokens += usage.input_tokens
        if usage.output_tokens is not None:
            self.total_output_tokens += usage.output_tokens
        if usage.thoughts_tokens is not None:
            self.total_output_tokens += usage.thoughts_tokens
        if usage.total_tokens is not None:
            self.total_tokens += usage.total_tokens
        elif usage.input_tokens is not None or usage.output_tokens is not None:
            self.total_tokens += (usage.input_tokens or 0) + (
                usage.output_tokens or 0
            )
        self.total_latency_ms = round(self.total_latency_ms + usage.latency_ms, 2)
        if usage.estimated_cost_usd is not None:
            self.estimated_cost_usd = round(
                (self.estimated_cost_usd or 0.0) + usage.estimated_cost_usd, 8
            )


class AgentTracer:
    """Writes per-case traces and append-only JSONL summaries without exposing keys."""

    def __init__(self, trace_dir: Path | None = None) -> None:
        self.trace_dir = trace_dir

    @staticmethod
    def utc_now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def save_trace(self, trace: AgentCaseTrace) -> Path | None:
        if self.trace_dir is None:
            return None
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(asdict(trace), ensure_ascii=False)
        jsonl_path = self.trace_dir / "agent_traces.jsonl"
        with jsonl_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(payload + "\n")

        case_path = self.trace_dir / f"{trace.case_id}.json"
        case_path.write_text(
            json.dumps(asdict(trace), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return case_path
