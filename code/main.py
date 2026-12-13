"""CLI entry point to run the marketing budget allocation agent on scored or sample requests.

Supports running either as `python code/main.py` or `python -m code.main`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

# Ensure repository root is importable when executed as `python code/main.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from code.agent import (  # noqa: E402
    AgentCaseTrace,
    AgentTracer,
    MarketingDecisionAgent,
    MediaInspector,
    create_llm_provider,
)
from code.tools import EvidenceRetriever, load_marketing_requests  # noqa: E402
from code.utils import AppConfig  # noqa: E402


OUTPUT_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def write_usage_report(
    traces: list[AgentCaseTrace],
    report_path: Path,
    *,
    run_mode: str,
) -> None:
    """Generate evaluation/usage_report.md strictly from the full-run agent traces."""
    n = len(traces)
    by_model: dict[tuple[str, str], dict[str, float | int]] = {}
    fallback_cases = 0
    llm_cases = 0

    for t in traces:
        if t.fallback_used or t.decision_source != "gemini":
            fallback_cases += 1
        else:
            llm_cases += 1

        if t.usages:
            for u in t.usages:
                key = (str(u.get("provider", t.provider)), str(u.get("model", t.model)))
                bucket = by_model.setdefault(
                    key,
                    {
                        "calls": 0,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "total_tokens": 0,
                        "cost_usd": 0.0,
                        "has_cost": 0,
                    },
                )
                bucket["calls"] += 1
                in_t = int(u.get("input_tokens") or 0)
                out_t = int(u.get("output_tokens") or 0) + int(
                    u.get("thoughts_tokens") or 0
                )
                tot_t = int(u.get("total_tokens") or (in_t + out_t))
                bucket["input_tokens"] += in_t
                bucket["output_tokens"] += out_t
                bucket["total_tokens"] += tot_t
                if u.get("estimated_cost_usd") is not None:
                    bucket["cost_usd"] = float(bucket["cost_usd"]) + float(
                        u["estimated_cost_usd"]
                    )
                    bucket["has_cost"] = 1
        else:
            key = (t.provider, t.model)
            by_model.setdefault(
                key,
                {
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "cost_usd": 0.0,
                    "has_cost": 1,
                },
            )

    total_calls = sum(int(b["calls"]) for b in by_model.values())
    total_in = sum(int(b["input_tokens"]) for b in by_model.values())
    total_out = sum(int(b["output_tokens"]) for b in by_model.values())
    total_tok = sum(int(b["total_tokens"]) for b in by_model.values())
    total_cost = sum(float(b["cost_usd"]) for b in by_model.values())

    avg_tok = round(total_tok / n, 2) if n else 0.0
    avg_cost = round(total_cost / n, 8) if n else 0.0

    lines = [
        "# Token Usage and Cost Analysis",
        "",
        f"- **Run Mode:** `{run_mode}`",
        f"- **Requests Processed:** {n}",
        f"- **Pure LLM Decisions:** {llm_cases}",
        f"- **Deterministic Fallback Decisions:** {fallback_cases}",
        "",
        "## Per-Provider / Model Breakdown",
        "",
        "| Provider | Model | Model Calls | Input Tokens | Output Tokens (incl. thinking) | Total Tokens | Estimated Cost (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (prov, mod), b in sorted(by_model.items()):
        cost_str = f"${float(b['cost_usd']):.6f}" if b["has_cost"] else "unknown"
        lines.append(
            f"| `{prov}` | `{mod}` | {b['calls']} | {b['input_tokens']} | "
            f"{b['output_tokens']} | {b['total_tokens']} | {cost_str} |"
        )

    lines.extend(
        [
            "",
            "## Overall Totals & Per-Request Averages",
            "",
            f"- **Total Model Calls:** {total_calls}",
            f"- **Total Input Tokens:** {total_in}",
            f"- **Total Output Tokens:** {total_out}",
            f"- **Total Tokens:** {total_tok}",
            f"- **Average Tokens per Request ({n} requests):** {avg_tok}",
            f"- **Estimated Total Cost (USD):** ${total_cost:.6f}",
            f"- **Estimated Cost per Request ({n} requests):** ${avg_cost:.8f}",
            "",
            "## Notes",
            "",
            "- All metrics above come strictly from the full-dataset run traces that produced the submitted `output.csv`.",
            "- No API keys, credentials, or sensitive configuration values are stored in this report.",
        ]
    )
    if fallback_cases == n and total_calls == 0:
        lines.append(
            "- Because the full 500-case run executed in deterministic fallback mode (`--offline`, avoiding exhausted Free Tier Gemini quota), live model calls, token usage, and API cost for this run are `0`."
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def run_pipeline(
    *,
    requests_path: Path,
    output_path: Path,
    trace_dir: Path,
    usage_report_path: Path,
    offline: bool,
    limit: int | None = None,
) -> tuple[list[dict], list[AgentCaseTrace]]:
    """Run the agent across requests_path, write output_path and usage_report_path."""
    cfg = AppConfig.from_env()
    retriever = EvidenceRetriever(cfg.dataset_dir)
    requests = load_marketing_requests(requests_path)
    if limit is not None:
        requests = requests[:limit]

    provider = None
    run_mode = "deterministic_fallback (offline)"
    if not offline and cfg.get_api_key(cfg.llm_provider):
        provider = create_llm_provider(cfg)
        run_mode = f"live ({cfg.llm_provider}/{cfg.llm_model})"

    # Reset scored trace directory for a clean, 1:1 full-run trace archive
    trace_dir.mkdir(parents=True, exist_ok=True)
    for existing in trace_dir.glob("*.json"):
        existing.unlink()
    jsonl_file = trace_dir / "agent_traces.jsonl"
    if jsonl_file.exists():
        jsonl_file.unlink()

    agent = MarketingDecisionAgent(
        retriever=retriever,
        provider=provider,
        media_inspector=MediaInspector(
            dataset_dir=cfg.dataset_dir,
            provider=provider,
            cache_path=trace_dir / "media_cache.json" if provider else None,
        ),
        tracer=AgentTracer(trace_dir),
    )

    csv_rows: list[dict] = []
    traces: list[AgentCaseTrace] = []
    for idx, req in enumerate(requests, start=1):
        plan, trace = agent.run_case(req)
        csv_rows.append(plan.to_csv_row())
        traces.append(trace)
        if idx % 100 == 0 or idx == len(requests):
            print(f"Processed {idx}/{len(requests)} requests...", flush=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=OUTPUT_HEADER,
            lineterminator="\n",
        )
        writer.writeheader()
        for row in csv_rows:
            writer.writerow(row)

    write_usage_report(traces, usage_report_path, run_mode=run_mode)
    return csv_rows, traces


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    cfg = AppConfig.from_env()
    parser = argparse.ArgumentParser(
        description="Generate campaign allocation plans for marketing_requests.csv."
    )
    parser.add_argument(
        "--requests",
        type=Path,
        default=cfg.dataset_dir / "marketing_requests.csv",
        help="Path to input marketing_requests.csv.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=cfg.output_csv,
        help="Path to write output.csv.",
    )
    parser.add_argument(
        "--trace-dir",
        type=Path,
        default=cfg.repo_root / "code" / "traces" / "scored_run",
        help="Directory for per-case execution traces.",
    )
    parser.add_argument(
        "--usage-report",
        type=Path,
        default=cfg.repo_root / "code" / "evaluation" / "usage_report.md",
        help="Path to write evaluation/usage_report.md.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        default=os.environ.get("LLM_MODE", "").strip().lower() == "offline",
        help="Run without live LLM calls using deterministic constraint-verified fallback.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of requests to process (for testing).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rows, traces = run_pipeline(
        requests_path=args.requests.resolve(),
        output_path=args.output.resolve(),
        trace_dir=args.trace_dir.resolve(),
        usage_report_path=args.usage_report.resolve(),
        offline=args.offline,
        limit=args.limit,
    )
    print(
        f"Completed {len(rows)} rows -> {args.output.resolve()} "
        f"(traces={len(traces)}, usage_report={args.usage_report.resolve()})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
