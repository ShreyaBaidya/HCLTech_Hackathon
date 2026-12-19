"""
gold – PolicyFlow Gold layer package.

Exports the primary public functions used by the Streamlit frontend and
batch orchestration scripts.
"""

from gold.connection import get_connection, get_engine
from gold.schema import create_tables, drop_tables
from gold.loader import load_silver_to_gold
from gold.analytics import (
    policy_counts_by_type,
    premium_summary_by_region,
    overall_premium_summary,
    rejection_reason_distribution,
    data_quality_pass_rate,
    batch_processing_log,
    policy_type_premium_breakdown,
    regional_policy_summary,
)
from gold.reporting import (
    get_dashboard_summary,
    get_regional_report,
    get_rejection_report,
    get_quarantine_report,
    get_batch_report,
)
from gold.quarantine_export import get_rejected_records_csv, get_rejection_summary
from gold.reconciliation import reconcile_gold_load, verify_accounting_identity

__all__ = [
    # connection
    "get_connection",
    "get_engine",
    # schema
    "create_tables",
    "drop_tables",
    # loader
    "load_silver_to_gold",
    # analytics
    "policy_counts_by_type",
    "premium_summary_by_region",
    "overall_premium_summary",
    "rejection_reason_distribution",
    "data_quality_pass_rate",
    "batch_processing_log",
    "policy_type_premium_breakdown",
    "regional_policy_summary",
    # reporting
    "get_dashboard_summary",
    "get_regional_report",
    "get_rejection_report",
    "get_quarantine_report",
    "get_batch_report",
    # quarantine export
    "get_rejected_records_csv",
    "get_rejection_summary",
    # reconciliation
    "reconcile_gold_load",
    "verify_accounting_identity",
]
