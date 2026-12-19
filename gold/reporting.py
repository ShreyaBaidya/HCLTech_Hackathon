"""
gold.reporting – High-level reporting functions for the Streamlit frontend.

Each function assembles one coherent reporting object from several analytics
queries and returns a plain Python dict (or list of dicts) that can be fed
directly into Streamlit widgets:

    summary = get_dashboard_summary()
    st.metric("Total valid policies", summary["total_valid_policies"])
    st.dataframe(pd.DataFrame(summary["premium_by_region"]))

All functions accept an optional ``conn`` parameter for connection reuse.
"""

from __future__ import annotations

import logging
from decimal import Decimal

from gold.connection import get_connection
from gold.analytics import (
    policy_counts_by_type,
    premium_summary_by_region,
    overall_premium_summary,
    rejection_reason_distribution,
    data_quality_pass_rate,
    batch_processing_log,
    policy_type_premium_breakdown,
    regional_policy_summary,
    top_policies_by_premium,
    monthly_policy_starts,
)
from gold.quarantine_export import get_rejection_summary, get_rejected_records_csv

logger = logging.getLogger(__name__)


def _to_float(v) -> float | None:
    """Cast Decimal / int / str to float, return None for None."""
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _normalise_row(row: dict) -> dict:
    """Convert Decimal values in a dict to float for JSON/Streamlit compat."""
    return {
        k: (_to_float(v) if isinstance(v, Decimal) else v)
        for k, v in row.items()
    }


def get_dashboard_summary(conn=None) -> dict:
    """
    Top-level KPI summary for the Streamlit dashboard header.

    Returns
    -------
    dict with keys:
        total_valid_policies     int
        total_rejected_records   int
        total_input              int
        pass_rate_pct            float
        total_premium            float
        avg_premium              float
        policy_counts_by_type    list[dict]  – for a pie/bar chart
        premium_by_region        list[dict]  – for a bar chart
        rejection_distribution   list[dict]  – for a horizontal bar
    """
    _owned = conn is None
    if _owned:
        conn = get_connection(autocommit=True)
    try:
        quality = data_quality_pass_rate(conn=conn)
        premium = overall_premium_summary(conn=conn)
        by_type = [_normalise_row(r) for r in policy_counts_by_type(conn=conn)]
        by_region = [_normalise_row(r) for r in premium_summary_by_region(conn=conn)]
        rejections = [_normalise_row(r) for r in rejection_reason_distribution(conn=conn)]

        return {
            "total_valid_policies":   quality.get("total_valid", 0),
            "total_rejected_records": quality.get("total_rejected", 0),
            "total_input":            quality.get("total_input", 0),
            "pass_rate_pct":          quality.get("pass_rate_pct", 0.0),
            "total_premium":          _to_float(premium.get("total_premium")),
            "avg_premium":            _to_float(premium.get("avg_premium")),
            "min_premium":            _to_float(premium.get("min_premium")),
            "max_premium":            _to_float(premium.get("max_premium")),
            "median_premium":         _to_float(premium.get("median_premium")),
            "policy_counts_by_type":  by_type,
            "premium_by_region":      by_region,
            "rejection_distribution": rejections,
        }
    finally:
        if _owned:
            conn.close()


def get_regional_report(conn=None) -> list[dict]:
    """
    Per-region quality and premium summary.

    Returns a list of dicts, one per region, with keys:
        source_region, valid_count, rejected_count, total_input,
        pass_rate_pct, avg_premium, total_premium,
        policy_type_breakdown  list[dict]  – counts per type in this region
    """
    _owned = conn is None
    if _owned:
        conn = get_connection(autocommit=True)
    try:
        summary_rows = regional_policy_summary(conn=conn)
        breakdown_rows = policy_type_premium_breakdown(conn=conn)

        # Group breakdown by region
        breakdown_by_region: dict[str, list[dict]] = {}
        for row in breakdown_rows:
            region = row["source_region"]
            breakdown_by_region.setdefault(region, []).append({
                "policy_type":   row["policy_type"],
                "policy_count":  row["policy_count"],
                "avg_premium":   _to_float(row["avg_premium"]),
                "total_premium": _to_float(row["total_premium"]),
            })

        result = []
        for row in summary_rows:
            region = row["source_region"]
            result.append({
                **{k: (_to_float(v) if isinstance(v, Decimal) else v)
                   for k, v in row.items()},
                "policy_type_breakdown": breakdown_by_region.get(region, []),
            })
        return result
    finally:
        if _owned:
            conn.close()


def get_rejection_report(conn=None) -> dict:
    """
    Full rejection breakdown for the data-quality tab.

    Returns
    -------
    dict with keys:
        reason_distribution  list[dict]  – rejection_reason + count + pct
        total_rejected       int
        top_rejection_reason str
    """
    _owned = conn is None
    if _owned:
        conn = get_connection(autocommit=True)
    try:
        distribution = [_normalise_row(r) for r in rejection_reason_distribution(conn=conn)]
        total = sum(r["record_count"] for r in distribution)
        top = distribution[0]["rejection_reason"] if distribution else ""
        return {
            "reason_distribution":  distribution,
            "total_rejected":       total,
            "top_rejection_reason": top,
        }
    finally:
        if _owned:
            conn.close()


def get_batch_report(limit: int = 20, conn=None) -> list[dict]:
    """
    Recent batch processing history for the audit / ops tab.

    Parameters
    ----------
    limit : int
        Number of most-recent batches to return.

    Returns
    -------
    list of dicts with batch processing statistics.
    """
    _owned = conn is None
    if _owned:
        conn = get_connection(autocommit=True)
    try:
        rows = batch_processing_log(limit=limit, conn=conn)
        return [_normalise_row(r) for r in rows]
    finally:
        if _owned:
            conn.close()


def get_quarantine_report(conn=None) -> dict:
    """
    Full quarantine / rejection report for the Streamlit data-quality tab.

    Combines the richer ``get_rejection_summary()`` (reason distribution,
    region breakdown, raw-value coverage, per-batch counts, validation vs
    duplicate split) with the accounting-identity check so the caller gets
    everything needed to build a complete data-quality page in one call.

    Parameters
    ----------
    conn : PyMySQL connection, optional
        Reused across all sub-queries for efficiency.

    Returns
    -------
    dict with keys:
        total_rejected          int
        reason_distribution     list[dict]  – rejection_reason + count + pct
        region_breakdown        list[dict]  – per region rejected counts
        file_breakdown          list[dict]  – per (region, file) counts
        validation_vs_duplicate dict        – {validation_failures, duplicate_rejections}
        raw_value_coverage      dict        – raw column population stats
        per_batch               list[dict]  – per-batch rejected counts
        accounting_identity     dict        – {holds, total_valid, total_rejected,
                                               total_accounted, log_input, difference, message}

    Usage in Streamlit
    ------------------
        from gold.reporting import get_quarantine_report
        import pandas as pd

        q = get_quarantine_report()

        col1, col2, col3 = st.columns(3)
        col1.metric("Total rejected", q["total_rejected"])
        col2.metric("Validation failures",
                    q["validation_vs_duplicate"]["validation_failures"])
        col3.metric("Duplicate rejections",
                    q["validation_vs_duplicate"]["duplicate_rejections"])

        st.subheader("Rejection reasons")
        st.dataframe(pd.DataFrame(q["reason_distribution"]))

        st.subheader("By region")
        st.dataframe(pd.DataFrame(q["region_breakdown"]))

        st.subheader("Accounting identity")
        ai = q["accounting_identity"]
        st.success(ai["message"]) if ai["holds"] else st.error(ai["message"])
    """
    from gold.reconciliation import verify_accounting_identity

    _owned = conn is None
    if _owned:
        conn = get_connection(autocommit=True)
    try:
        summary = get_rejection_summary(conn=conn)
        accounting = verify_accounting_identity(conn=conn)
        return {**summary, "accounting_identity": accounting}
    finally:
        if _owned:
            conn.close()


def get_full_report(conn=None) -> dict:
    """
    Convenience wrapper that assembles every report section in one call.

    Reuses a single connection across all queries for efficiency.

    Returns
    -------
    dict with keys:
        dashboard_summary  dict
        regional_report    list[dict]
        rejection_report   dict
        quarantine_report  dict
        batch_report       list[dict]
        top_policies       list[dict]
        monthly_starts     list[dict]
    """
    _owned = conn is None
    if _owned:
        conn = get_connection(autocommit=True)
    try:
        return {
            "dashboard_summary": get_dashboard_summary(conn=conn),
            "regional_report":   get_regional_report(conn=conn),
            "rejection_report":  get_rejection_report(conn=conn),
            "quarantine_report": get_quarantine_report(conn=conn),
            "batch_report":      get_batch_report(conn=conn),
            "top_policies":      [_normalise_row(r)
                                   for r in top_policies_by_premium(10, conn=conn)],
            "monthly_starts":    monthly_policy_starts(conn=conn),
        }
    finally:
        if _owned:
            conn.close()
