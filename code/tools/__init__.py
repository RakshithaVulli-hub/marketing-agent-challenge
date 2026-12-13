"""Deterministic read-only SQLite tools and metric calculators."""

from .brief_loader import CampaignBriefStore
from .db_connection import ReadOnlyDatabasePool, load_marketing_requests
from .evidence_retriever import EvidenceRetriever
from .metrics_engine import (
    allocate_budget_deterministically,
    build_case_evidence,
    check_secondary_limit,
    classify_outcome_status,
    compute_effective_cap,
    compute_primary_metric,
    compute_projected_block_metrics,
    evaluate_delivery,
    evaluate_secondary_metric,
)

__all__ = [
    "CampaignBriefStore",
    "EvidenceRetriever",
    "ReadOnlyDatabasePool",
    "allocate_budget_deterministically",
    "build_case_evidence",
    "check_secondary_limit",
    "classify_outcome_status",
    "compute_effective_cap",
    "compute_primary_metric",
    "compute_projected_block_metrics",
    "evaluate_delivery",
    "evaluate_secondary_metric",
    "load_marketing_requests",
]
