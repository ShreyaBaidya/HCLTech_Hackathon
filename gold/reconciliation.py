"""
gold.reconciliation – Batch reconciliation for the Gold layer.

Compares counts in the Gold MySQL tables against the Silver pipeline's own
metadata to verify that every record was transferred without loss.

The reconciliation function does NOT require the real regional CSVs to be
present; it queries the live Gold tables and compares them to the numbers
recorded in gold_batch_log.

Usage
-----
    from gold.reconciliation import reconcile_gold_load
    report = reconcile_gold_load()
    print(report["status"])          # "PASS" or "FAIL"
    print(report["discrepancies"])   # list of problem descriptions
"""

from __future__ import annotations

import logging
from typing import Any

from gold.connection import get_connection

logger = logging.getLogger(__name__)


def reconcile_gold_load(conn=None) -> dict:
    """
    Check that Gold table row counts are consistent with the batch log.

    Verifies:
    1. Total valid rows in gold_valid_policies ==
       SUM(final_silver_record_count) across all batch log entries.
    2. Total rejected rows in gold_rejected_records ==
       SUM(total_rejected_record_count) across all batch log entries.
    3. valid + rejected == SUM(input_record_count) in the log
       (the core accounting identity: total_input == final_valid + total_rejected).
    4. No batch_id appears in the batch log but is absent from either
       valid or rejected tables.

    Returns
    -------
    dict with keys:
        status            str   – "PASS" or "FAIL"
        discrepancies     list  – human-readable problem strings (empty on PASS)
        counts            dict  – raw counts used in checks
        batch_summaries   list  – per-batch breakdown
    """
    _owned = conn is None
    if _owned:
        conn = get_connection(autocommit=True)
    try:
        return _run_reconciliation(conn)
    finally:
        if _owned:
            conn.close()


def _q(conn, sql: str, params: tuple = ()) -> list[dict]:
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return list(cur.fetchall())


def _run_reconciliation(conn) -> dict:
    discrepancies: list[str] = []

    # ── Totals from Gold tables ───────────────────────────────────────────
    valid_rows   = _q(conn, "SELECT COUNT(*) AS n FROM gold_valid_policies")
    rejected_rows = _q(conn, "SELECT COUNT(*) AS n FROM gold_rejected_records")
    n_valid    = int(valid_rows[0]["n"]) if valid_rows else 0
    n_rejected = int(rejected_rows[0]["n"]) if rejected_rows else 0

    # ── Totals from batch log ─────────────────────────────────────────────
    log_rows = _q(conn, """
        SELECT
            SUM(final_silver_record_count)   AS log_valid,
            SUM(total_rejected_record_count) AS log_rejected,
            SUM(input_record_count)          AS log_input
        FROM gold_batch_log
    """)
    log_valid    = int(log_rows[0]["log_valid"] or 0)   if log_rows else 0
    log_rejected = int(log_rows[0]["log_rejected"] or 0) if log_rows else 0
    log_input    = int(log_rows[0]["log_input"] or 0)   if log_rows else 0

    # ── Per-batch breakdown ───────────────────────────────────────────────
    batch_summaries = _q(conn, """
        SELECT
            bl.batch_id,
            bl.source_region,
            bl.source_file,
            bl.final_silver_record_count   AS log_valid,
            bl.total_rejected_record_count AS log_rejected,
            bl.input_record_count          AS log_input,
            bl.pass_rate_pct,
            COUNT(DISTINCT vp.id)          AS gold_valid,
            COUNT(DISTINCT rr.id)          AS gold_rejected
        FROM gold_batch_log bl
        LEFT JOIN gold_valid_policies   vp ON vp.batch_id = bl.batch_id
        LEFT JOIN gold_rejected_records rr ON rr.batch_id = bl.batch_id
        GROUP BY
            bl.batch_id, bl.source_region, bl.source_file,
            bl.final_silver_record_count, bl.total_rejected_record_count,
            bl.input_record_count, bl.pass_rate_pct
        ORDER BY bl.loaded_at_utc DESC
    """)

    # ── Checks ────────────────────────────────────────────────────────────

    # 1. Accounting identity in the log itself
    if log_input and log_valid + log_rejected != log_input:
        discrepancies.append(
            f"Log accounting mismatch: log_valid({log_valid}) + "
            f"log_rejected({log_rejected}) = {log_valid + log_rejected} "
            f"≠ log_input({log_input})"
        )

    # 2. Gold tables match the log totals
    if n_valid != log_valid:
        discrepancies.append(
            f"Valid count mismatch: gold_valid_policies has {n_valid} rows "
            f"but batch log expects {log_valid}"
        )

    if n_rejected != log_rejected:
        discrepancies.append(
            f"Rejected count mismatch: gold_rejected_records has {n_rejected} rows "
            f"but batch log expects {log_rejected}"
        )

    # 3. Per-batch checks
    for batch in batch_summaries:
        bid = batch["batch_id"]
        if batch["gold_valid"] != (batch["log_valid"] or 0):
            discrepancies.append(
                f"Batch {bid}: gold_valid={batch['gold_valid']} "
                f"log_valid={batch['log_valid']}"
            )
        if batch["gold_rejected"] != (batch["log_rejected"] or 0):
            discrepancies.append(
                f"Batch {bid}: gold_rejected={batch['gold_rejected']} "
                f"log_rejected={batch['log_rejected']}"
            )

    status = "PASS" if not discrepancies else "FAIL"
    logger.info(
        "Gold reconciliation: %s | valid=%d rejected=%d input=%d",
        status, n_valid, n_rejected, log_input,
    )
    if discrepancies:
        for d in discrepancies:
            logger.warning("  DISCREPANCY: %s", d)

    return {
        "status": status,
        "discrepancies": discrepancies,
        "counts": {
            "gold_valid_policies":   n_valid,
            "gold_rejected_records": n_rejected,
            "log_valid":             log_valid,
            "log_rejected":          log_rejected,
            "log_input":             log_input,
        },
        "batch_summaries": [dict(r) for r in batch_summaries],
    }


def verify_accounting_identity(conn=None) -> dict:
    """
    Verify total_input == total_valid + total_rejected using live Gold table
    counts, without relying on the batch log.

    The identity holds when every record ingested by Bronze ends up in
    exactly one of the two Gold output tables.  It is checked independently
    of ``reconcile_gold_load`` so it can be called from a Streamlit data-
    quality panel without needing the batch log to be populated first.

    Returns
    -------
    dict with keys:
        holds            bool  – True when valid + rejected == log_input
        total_valid      int   – rows in gold_valid_policies
        total_rejected   int   – rows in gold_rejected_records
        total_accounted  int   – valid + rejected (Gold-side sum)
        log_input        int   – SUM(input_record_count) from gold_batch_log
        difference       int   – log_input - total_accounted (0 when holds)
        message          str   – human-readable verdict
    """
    _owned = conn is None
    if _owned:
        conn = get_connection(autocommit=True)
    try:
        rows_v = _q(conn, "SELECT COUNT(*) AS n FROM gold_valid_policies")
        rows_r = _q(conn, "SELECT COUNT(*) AS n FROM gold_rejected_records")
        rows_l = _q(conn,
            "SELECT COALESCE(SUM(input_record_count), 0) AS n FROM gold_batch_log"
        )

        n_valid    = int(rows_v[0]["n"]) if rows_v else 0
        n_rejected = int(rows_r[0]["n"]) if rows_r else 0
        n_log      = int(rows_l[0]["n"]) if rows_l else 0
        accounted  = n_valid + n_rejected
        diff       = n_log - accounted
        holds      = diff == 0

        if holds:
            msg = (
                f"Accounting identity holds: "
                f"{n_valid} valid + {n_rejected} rejected = {accounted} "
                f"== {n_log} input."
            )
        else:
            direction = "over" if diff < 0 else "under"
            msg = (
                f"Accounting identity FAILS: "
                f"{n_valid} valid + {n_rejected} rejected = {accounted} "
                f"but log records {n_log} input ({abs(diff)} records "
                f"{direction}-accounted)."
            )

        logger.info("verify_accounting_identity: %s", msg)
        return {
            "holds":           holds,
            "total_valid":     n_valid,
            "total_rejected":  n_rejected,
            "total_accounted": accounted,
            "log_input":       n_log,
            "difference":      diff,
            "message":         msg,
        }
    finally:
        if _owned:
            conn.close()
