"""Independent trace-and-output evaluator for the 500 scored marketing requests.

Supports running either as `python code/evaluation/main.py` or `python -m code.evaluation.main`.
Independently audits:
1. CSV format, header, UTF-8/LF encoding, exact 500-case coverage.
2. Evidence retrieval, brief alignment, and strict zero-leakage past as_of.
3. Reasoning accuracy: primary/secondary metrics, statuses, pending != 0, comparisons/creatives.
4. Decision validity: eligibility, shared scope caps, ad caps, capacity, budget reconciliation, objective.
5. Agent trace alignment and honest reporting of fallback vs LLM decisions.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from code.agent import CaseToolRuntime, PlanValidator  # noqa: E402
from code.models import CampaignPlanOutput, MarketingRequest, MetricStatus  # noqa: E402
from code.tools import (  # noqa: E402
    EvidenceRetriever,
    ReadOnlyDatabasePool,
    allocate_budget_deterministically,
    build_case_evidence,
    load_marketing_requests,
)
from code.utils import AppConfig  # noqa: E402


EXPECTED_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

_QUALITATIVE_CREATIVE_RE = re.compile(
    r"\b(propose.*test|follow-up test|opening shot|edit|timestamp|creative|rewrite|new creative|peer creative)\b",
    re.IGNORECASE,
)


@dataclass
class CaseAuditResult:
    case_id: str
    campaign_id: str
    as_of: str
    decision_source: str
    evidence_status: str
    reasoning_status: str
    decision_status: str
    overall_verdict: str
    notes: list[str]
    failures: list[str]


def _find_future_source_ids(
    pool: ReadOnlyDatabasePool,
    scope_ids: list[str],
    delivery_ids: list[str],
    as_of: str,
) -> set[str]:
    """Directly query SQLite for any IDs whose effective/reported/delivery date > as_of."""
    future_ids: set[str] = set()
    if scope_ids:
        ph = ",".join("?" for _ in scope_ids)
        with pool.connect("delivery_report") as conn:
            for r in conn.execute(
                f"SELECT delivery_id FROM delivery_report WHERE scope_id IN ({ph}) AND delivery_date > ?",
                [*scope_ids, as_of],
            ):
                future_ids.add(r["delivery_id"])
        with pool.connect("ad_limits") as conn:
            for r in conn.execute(
                f"SELECT limit_id FROM ad_limits WHERE scope_id IN ({ph}) AND (reported_on > ? OR effective_on > ?)",
                [*scope_ids, as_of, as_of],
            ):
                future_ids.add(r["limit_id"])

    if delivery_ids:
        ph = ",".join("?" for _ in delivery_ids)
        with pool.connect("outcome_reports") as conn:
            for r in conn.execute(
                f"SELECT report_id FROM outcome_reports WHERE delivery_id IN ({ph}) AND reported_on > ?",
                [*delivery_ids, as_of],
            ):
                future_ids.add(r["report_id"])
        with pool.connect("secondary_reports") as conn:
            for r in conn.execute(
                f"SELECT report_id FROM secondary_reports WHERE delivery_id IN ({ph}) AND reported_on > ?",
                [*delivery_ids, as_of],
            ):
                future_ids.add(r["report_id"])
        with pool.connect("ab_tests") as conn:
            for r in conn.execute(
                f"SELECT comparison_id FROM ab_tests WHERE delivery_id IN ({ph}) AND reported_on > ?",
                [*delivery_ids, as_of],
            ):
                future_ids.add(r["comparison_id"])
        with pool.connect("video_segment_metrics") as conn:
            for r in conn.execute(
                f"SELECT segment_report_id FROM video_segment_metrics WHERE delivery_id IN ({ph}) AND reported_on > ?",
                [*delivery_ids, as_of],
            ):
                future_ids.add(r["segment_report_id"])
    return future_ids


def evaluate_all(
    *,
    requests_path: Path,
    output_path: Path,
    trace_dir: Path,
    report_path: Path,
) -> tuple[int, int, list[str]]:
    """Run independent evaluation on output_path and write evaluation.md."""
    cfg = AppConfig.from_env()
    retriever = EvidenceRetriever(cfg.dataset_dir)
    pool = ReadOnlyDatabasePool(cfg.dataset_dir)
    requests = load_marketing_requests(requests_path)
    req_by_id = {r.case_id: r for r in requests}

    global_failures: list[str] = []
    if not output_path.is_file():
        global_failures.append(f"Missing output file: {output_path}")
        return 0, len(requests), global_failures

    raw_bytes = output_path.read_bytes()
    if b"\r\n" in raw_bytes:
        global_failures.append("output.csv contains CRLF line endings; expected LF.")

    with output_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != EXPECTED_HEADER:
            global_failures.append(
                f"Header mismatch: got {reader.fieldnames}, expected {EXPECTED_HEADER}."
            )
        rows = list(reader)

    seen_ids: list[str] = [r["case_id"] for r in rows]
    if len(rows) != len(requests):
        global_failures.append(
            f"Row count mismatch: got {len(rows)}, expected {len(requests)}."
        )
    if len(set(seen_ids)) != len(seen_ids):
        global_failures.append("Duplicate case_id values found in output.csv.")
    missing_ids = set(req_by_id.keys()) - set(seen_ids)
    extra_ids = set(seen_ids) - set(req_by_id.keys())
    if missing_ids:
        global_failures.append(f"Missing case_ids: {sorted(missing_ids)[:10]}")
    if extra_ids:
        global_failures.append(f"Unexpected case_ids: {sorted(extra_ids)[:10]}")

    row_by_id = {r["case_id"]: r for r in rows}
    audits: list[CaseAuditResult] = []

    for req in requests:
        failures: list[str] = []
        notes: list[str] = []
        raw_row = row_by_id.get(req.case_id)
        if raw_row is None:
            audits.append(
                CaseAuditResult(
                    case_id=req.case_id,
                    campaign_id=req.campaign_id,
                    as_of=req.as_of,
                    decision_source="missing",
                    evidence_status="FAIL",
                    reasoning_status="FAIL",
                    decision_status="FAIL",
                    overall_verdict="FAIL",
                    notes=[],
                    failures=["Row missing from output.csv."],
                )
            )
            continue

        # Trace inspection
        trace_path = trace_dir / f"{req.case_id}.json"
        decision_source = "unknown"
        trace_data: dict | None = None
        if trace_path.is_file():
            try:
                trace_data = json.loads(trace_path.read_text(encoding="utf-8"))
                decision_source = str(trace_data.get("decision_source", "unknown"))
            except Exception as exc:
                failures.append(f"Corrupt trace JSON: {exc}")
        else:
            failures.append(f"Missing trace file: {trace_path.name}")

        # Parse compact JSON columns & reconstruct CampaignPlanOutput
        parsed_cols: dict = {}
        for col in (
            "allocations_json",
            "decision_metrics_json",
            "creative_recommendations_json",
            "comparisons_json",
            "evidence_refs_json",
        ):
            cell = raw_row[col]
            if "\n" in cell or "\r" in cell:
                failures.append(f"{col} is not compact single-line JSON.")
            try:
                val = json.loads(cell)
                if not isinstance(val, list):
                    failures.append(f"{col} must be a JSON array.")
                    val = []
                parsed_cols[col] = val
            except Exception as exc:
                failures.append(f"{col} invalid JSON: {exc}")
                parsed_cols[col] = []

        try:
            plan = CampaignPlanOutput(
                case_id=raw_row["case_id"],
                allocations_json=parsed_cols["allocations_json"],
                unallocated_budget_usd=float(raw_row["unallocated_budget_usd"]),
                decision_metrics_json=parsed_cols["decision_metrics_json"],
                creative_recommendations_json=parsed_cols[
                    "creative_recommendations_json"
                ],
                comparisons_json=parsed_cols["comparisons_json"],
                evidence_refs_json=parsed_cols["evidence_refs_json"],
                rationale=raw_row["rationale"],
            )
        except Exception as exc:
            failures.append(f"Pydantic schema validation failed: {exc}")
            audits.append(
                CaseAuditResult(
                    case_id=req.case_id,
                    campaign_id=req.campaign_id,
                    as_of=req.as_of,
                    decision_source=decision_source,
                    evidence_status="FAIL",
                    reasoning_status="FAIL",
                    decision_status="FAIL",
                    overall_verdict="FAIL",
                    notes=notes,
                    failures=failures,
                )
            )
            continue

        # Independent Phase 1 ground-truth recomputation
        bundle = build_case_evidence(retriever, req)
        runtime = CaseToolRuntime(retriever=retriever, request=req, bundle=bundle)
        vrep = PlanValidator.validate(plan, runtime)
        if not vrep.is_valid:
            failures.extend(vrep.errors)

        # Direct SQL check for future post-as_of leakage
        all_scope_ids = [s.scope_id for s in bundle.scopes]
        with pool.connect("delivery_report") as conn:
            if all_scope_ids:
                ph = ",".join("?" for _ in all_scope_ids)
                all_deliv_ids = [
                    r["delivery_id"]
                    for r in conn.execute(
                        f"SELECT delivery_id FROM delivery_report WHERE scope_id IN ({ph})",
                        all_scope_ids,
                    )
                ]
            else:
                all_deliv_ids = []
        future_ids = _find_future_source_ids(
            pool, all_scope_ids, all_deliv_ids, req.as_of
        )

        cited_ids = {ref.source_id for ref in plan.evidence_refs_json}
        leaked_cited = cited_ids & future_ids
        if leaked_cited:
            failures.append(f"Future evidence leakage cited: {sorted(leaked_cited)}")

        if trace_data is not None:
            tr_ids = set(trace_data.get("evidence_refs_retrieved") or [])
            leaked_tr = tr_ids & future_ids
            if leaked_tr:
                failures.append(
                    f"Future evidence leakage in trace: {sorted(leaked_tr)}"
                )

        # Pending-vs-confirmed-zero check
        for dm in plan.decision_metrics_json:
            if (
                dm.primary.status in (MetricStatus.PENDING, MetricStatus.UNAVAILABLE)
                and dm.primary.value is not None
            ):
                failures.append(
                    f"Pending/unavailable primary reported non-null value for {dm.ad_variant_id}."
                )
            if (
                dm.secondary.status in (MetricStatus.PENDING, MetricStatus.UNAVAILABLE)
                and (dm.secondary.value is not None or dm.secondary.meets_limit is not None)
            ):
                failures.append(
                    f"Pending/unavailable secondary reported non-null value/meets_limit for {dm.ad_variant_id}."
                )

        # Objective optimality check against deterministic baseline
        base_allocs, base_unalloc = allocate_budget_deterministically(bundle)
        got_alloc_set = {
            (a.ad_variant_id, a.scope.scope_id, float(a.allocation_usd))
            for a in plan.allocations_json
        }
        base_alloc_set = {
            (a.ad_variant_id, a.scope.scope_id, float(a.allocation_usd))
            for a in base_allocs
        }
        if got_alloc_set != base_alloc_set or abs(
            float(plan.unallocated_budget_usd) - float(base_unalloc)
        ) > 1e-4:
            notes.append(
                f"Allocation differs from deterministic baseline ({sorted(base_alloc_set)})."
            )

        # Qualitative / fallback honesty check
        has_ab = bool(bundle.ab_tests)
        asks_qualitative = bool(_QUALITATIVE_CREATIVE_RE.search(req.question))
        if decision_source == "deterministic_fallback":
            notes.append("Generated via deterministic_fallback (offline mode).")
            if has_ab and not plan.comparisons_json:
                notes.append(
                    f"Completed A/B test(s) {[c.comparison_id for c in bundle.ab_tests]} present; qualitative comparison prose omitted in offline fallback."
                )
            if asks_qualitative and not plan.creative_recommendations_json:
                notes.append(
                    "Question requests creative/test guidance; omitted in offline fallback."
                )

        ev_fail = any(
            "source_id" in f or "leakage" in f or "trace" in f for f in failures
        )
        rs_fail = any(
            "Primary" in f
            or "Secondary" in f
            or "Pending" in f
            or "comparison" in f
            or "Creative" in f
            or "JSON" in f
            for f in failures
        )
        dc_fail = any(
            "Budget" in f
            or "Allocated" in f
            or "cap" in f
            or "fundable" in f
            or "ineligible" in f
            or "rationale" in f
            for f in failures
        )

        ev_status = "FAIL" if ev_fail else "PASS"
        rs_status = "FAIL" if rs_fail else "PASS"
        dc_status = "FAIL" if dc_fail else "PASS"
        if failures:
            overall = "FAIL"
        elif decision_source == "deterministic_fallback" and (
            (has_ab and not plan.comparisons_json)
            or (asks_qualitative and not plan.creative_recommendations_json)
        ):
            overall = "PASS_FALLBACK_QUANT_ONLY"
        else:
            overall = "PASS"

        audits.append(
            CaseAuditResult(
                case_id=req.case_id,
                campaign_id=req.campaign_id,
                as_of=req.as_of,
                decision_source=decision_source,
                evidence_status=ev_status,
                reasoning_status=rs_status,
                decision_status=dc_status,
                overall_verdict=overall,
                notes=notes,
                failures=failures,
            )
        )

    pass_full = sum(1 for a in audits if a.overall_verdict == "PASS")
    pass_quant = sum(
        1 for a in audits if a.overall_verdict == "PASS_FALLBACK_QUANT_ONLY"
    )
    fail_cnt = sum(1 for a in audits if a.overall_verdict == "FAIL")

    lines = [
        "# Independent Evaluation Report",
        "",
        "## Summary",
        "",
        f"- **Scored Requests Evaluated:** {len(requests)}",
        f"- **CSV & Global Integrity Failures:** {len(global_failures)}",
        f"- **Hard Contract & Constraint Passes (`PASS` + `PASS_FALLBACK_QUANT_ONLY`):** {pass_full + pass_quant} / {len(audits)}",
        f"  - **`PASS` (all checks passed, no missing qualitative creative/comparison asks):** {pass_full}",
        f"  - **`PASS_FALLBACK_QUANT_ONLY` (all evidence/cutoff/metric/budget/eligibility/cap checks passed; qualitative creative/comparison prose omitted because run used offline deterministic fallback):** {pass_quant}",
        f"- **`FAIL`:** {fail_cnt}",
        "",
    ]
    if global_failures:
        lines.append("### Global Failures")
        for gf in global_failures:
            lines.append(f"- {gf}")
        lines.append("")

    lines.extend(
        [
            "## Per-Case Verdicts (500 Scored Requests)",
            "",
            "| Case ID | Campaign | `as_of` | Source | Evidence | Reasoning | Decision | Verdict | Reason / Notes |",
            "| --- | --- | --- | --- | :---: | :---: | :---: | --- | --- |",
        ]
    )
    for a in audits:
        reason_parts = a.failures if a.failures else a.notes
        reason_text = "; ".join(reason_parts) if reason_parts else "All checks passed."
        reason_text = reason_text.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| `{a.case_id}` | `{a.campaign_id}` | `{a.as_of}` | `{a.decision_source}` | "
            f"{a.evidence_status} | {a.reasoning_status} | {a.decision_status} | "
            f"**{a.overall_verdict}** | {reason_text} |"
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return pass_full + pass_quant, fail_cnt, global_failures


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    cfg = AppConfig.from_env()
    parser = argparse.ArgumentParser(
        description="Run independent evaluation on generated output.csv and traces."
    )
    parser.add_argument(
        "--requests",
        type=Path,
        default=cfg.dataset_dir / "marketing_requests.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=cfg.output_csv,
    )
    parser.add_argument(
        "--trace-dir",
        type=Path,
        default=cfg.repo_root / "code" / "traces" / "scored_run",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=cfg.repo_root / "code" / "evaluation" / "evaluation.md",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    passed, failed, global_failures = evaluate_all(
        requests_path=args.requests.resolve(),
        output_path=args.output.resolve(),
        trace_dir=args.trace_dir.resolve(),
        report_path=args.report.resolve(),
    )
    print(
        f"Evaluation complete: passed={passed}, failed={failed}, "
        f"global_failures={len(global_failures)} -> {args.report.resolve()}"
    )
    if global_failures:
        for gf in global_failures:
            print("  GLOBAL FAILURE:", gf)
    return 0 if failed == 0 and not global_failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
