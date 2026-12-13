"""Validate the deterministic evidence engine against all 37 sample requests.

Does not hardcode any case IDs, brand names, or expected labels; compares
computed metrics, statuses, secondary limit checks, and baseline allocations
against dataset/sample_output.csv purely by structural & numerical correspondence.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from code.tools import (
    EvidenceRetriever,
    allocate_budget_deterministically,
    build_case_evidence,
    load_marketing_requests,
)
from code.utils import AppConfig


def main() -> int:
    cfg = AppConfig.from_env()
    retriever = EvidenceRetriever(cfg.dataset_dir)
    sample_reqs = load_marketing_requests(cfg.dataset_dir / "sample_marketing_requests.csv")

    with (cfg.dataset_dir / "sample_output.csv").open("r", encoding="utf-8", newline="") as f:
        sample_out = {row["case_id"]: row for row in csv.DictReader(f)}

    metric_matches = 0
    metric_total = 0
    metric_mismatches: list[str] = []

    alloc_exact_matches = 0
    alloc_diffs: list[str] = []
    budget_reconciled = 0

    for req in sample_reqs:
        bundle = build_case_evidence(retriever, req)
        ref = sample_out[req.case_id]

        # Compare decision_metrics_json items against computed CandidateEvaluation
        cand_map = {(c.ad_id, c.scope_id): c for c in bundle.candidates}
        ref_dms = json.loads(ref["decision_metrics_json"])
        for rdm in ref_dms:
            metric_total += 1
            key = (rdm["ad_variant_id"], rdm["scope"]["scope_id"])
            cand = cand_map.get(key)
            if cand is None:
                metric_mismatches.append(f"{req.case_id} missing candidate {key}")
                continue

            rp = rdm["primary"]
            rs = rdm["secondary"]
            p_ok = (
                cand.primary.name == rp["name"]
                and cand.primary.status.value == rp["status"]
                and (
                    (cand.primary.value is None and rp["value"] is None)
                    or (
                        cand.primary.value is not None
                        and rp["value"] is not None
                        and abs(float(cand.primary.value) - float(rp["value"])) <= 0.02
                    )
                )
            )
            s_ok = (
                cand.secondary.name == rs["name"]
                and cand.secondary.status.value == rs["status"]
                and cand.secondary.meets_limit == rs["meets_limit"]
                and (
                    (cand.secondary.value is None and rs["value"] is None)
                    or (
                        cand.secondary.value is not None
                        and rs["value"] is not None
                        and abs(float(cand.secondary.value) - float(rs["value"])) <= 0.02
                    )
                )
            )
            if p_ok and s_ok:
                metric_matches += 1
            else:
                metric_mismatches.append(
                    f"{req.case_id} {key}: got primary={cand.primary.model_dump()} sec={cand.secondary.model_dump()} "
                    f"vs ref primary={rp} sec={rs}"
                )

        # Baseline allocator check
        allocs, unalloc = allocate_budget_deterministically(bundle)
        if abs(sum(a.allocation_usd for a in allocs) + unalloc - req.budget_usd) <= 1e-6:
            budget_reconciled += 1

        got_alloc_set = {
            (a.ad_variant_id, a.scope["scope_id"], float(a.allocation_usd))
            for a in allocs
        }
        ref_alloc_set = {
            (a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"]))
            for a in json.loads(ref["allocations_json"])
        }
        if got_alloc_set == ref_alloc_set and abs(float(unalloc) - float(ref["unallocated_budget_usd"])) <= 1e-6:
            alloc_exact_matches += 1
        else:
            alloc_diffs.append(
                f"{req.case_id}: got={sorted(got_alloc_set)} unalloc={unalloc} "
                f"vs ref={sorted(ref_alloc_set)} unalloc={ref['unallocated_budget_usd']}"
            )

    print(f"Sample requests evaluated: {len(sample_reqs)}")
    print(f"Decision metric items matched: {metric_matches} / {metric_total}")
    print(f"Budget reconciliation passed: {budget_reconciled} / {len(sample_reqs)}")
    print(f"Deterministic baseline allocations exact match: {alloc_exact_matches} / {len(sample_reqs)}")
    if metric_mismatches:
        print("\nMetric mismatches:")
        for m in metric_mismatches[:20]:
            print("  -", m)
    if alloc_diffs:
        print("\nAllocation differences (expected where question asks to hold/override/etc.):")
        for d in alloc_diffs[:20]:
            print("  -", d)
    return 0 if metric_matches == metric_total and budget_reconciled == len(sample_reqs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
