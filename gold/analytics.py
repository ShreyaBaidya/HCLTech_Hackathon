"""
gold.analytics – SQL analytics queries for the PolicyFlow Gold layer.

All functions accept an optional ``conn`` parameter.  When None, a new
connection is opened and closed inside the call.  When supplied, the caller
manages the connection lifecycle (useful for running several queries in one
round-trip or inside a transaction).

Every function returns a plain Python list of dicts so the results can be
consumed directly in Streamlit (st.dataframe(pd.DataFrame(result))) or
serialized to JSON for an API response.

No string interpolation is used for user-supplied values; table and column
names are fixed constants in the query strings.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from gold.connection import get_connection

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _query(sql: str, params: tuple = (), *, conn=None) -> list[dict]:
    """Execute *sql* with *params* and return all rows as list[dict]."""
    _owned = conn is None
    if _owned:
        conn = get_connection(autocommit=True)
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return list(cur.fetchall())
    finally:
        if _owned:
            conn.close()


def _scalar(sql: str, params: tuple = (), *, conn=None) -> Any:
    """Execute *sql* and return the first column of the first row."""
    rows = _query(sql, params, conn=conn)
    if not rows:
        return None
    return next(iter(rows[0].values()))


# ---------------------------------------------------------------------------
# Analytics functions
# ---------------------------------------------------------------------------

def policy_counts_by_type(conn=None) -> list[dict]:
    """
    Count of valid policies grouped by policy_type.

    Returns
    -------
    list of dicts with keys:
        policy_type   str
        policy_count  int
        pct_of_total  float  – percentage of all valid policies
    """
    sql = """
        SELECT
            COALESCE(policy_type, 'Unknown')      AS policy_type,
            COUNT(*)                              AS policy_count,
            ROUND(COUNT(*) * 100.0 /
                  NULLIF(SUM(COUNT(*)) OVER (), 0), 2) AS pct_of_total
        FROM gold_valid_policies
        GROUP BY policy_type
        ORDER BY policy_count DESC
    """
    return _query(sql, conn=conn)


def premium_summary_by_region(conn=None) -> list[dict]:
    """
    Total and average premium per source region across valid policies.

    Returns
    -------
    list of dicts with keys:
        source_region   str
        policy_count    int
        total_premium   Decimal
        avg_premium     Decimal
        min_premium     Decimal
        max_premium     Decimal
    """
    sql = """
        SELECT
            COALESCE(source_region, 'Unknown')   AS source_region,
            COUNT(*)                             AS policy_count,
            ROUND(SUM(premium_amount), 2)        AS total_premium,
            ROUND(AVG(premium_amount), 2)        AS avg_premium,
            ROUND(MIN(premium_amount), 2)        AS min_premium,
            ROUND(MAX(premium_amount), 2)        AS max_premium
        FROM gold_valid_policies
        WHERE premium_amount IS NOT NULL
        GROUP BY source_region
        ORDER BY total_premium DESC
    """
    return _query(sql, conn=conn)


def overall_premium_summary(conn=None) -> dict:
    """
    Aggregate premium statistics across all valid policies.

    Returns
    -------
    dict with keys:
        total_policies  int
        total_premium   Decimal
        avg_premium     Decimal
        min_premium     Decimal
        max_premium     Decimal
        median_premium  float   – approximate (uses AVG of middle rows)
    """
    sql = """
        SELECT
            COUNT(*)                      AS total_policies,
            ROUND(SUM(premium_amount), 2) AS total_premium,
            ROUND(AVG(premium_amount), 2) AS avg_premium,
            ROUND(MIN(premium_amount), 2) AS min_premium,
            ROUND(MAX(premium_amount), 2) AS max_premium
        FROM gold_valid_policies
        WHERE premium_amount IS NOT NULL
    """
    rows = _query(sql, conn=conn)
    if not rows:
        return {}
    result = dict(rows[0])

    # Approximate median via percentile_cont not available in older MySQL;
    # use the AVG-of-middle-two-rows approach.
    median_sql = """
        SELECT AVG(premium_amount) AS median_premium
        FROM (
            SELECT premium_amount
            FROM gold_valid_policies
            WHERE premium_amount IS NOT NULL
            ORDER BY premium_amount
            LIMIT 2
            OFFSET (SELECT FLOOR((COUNT(*) - 1) / 2)
                    FROM gold_valid_policies
                    WHERE premium_amount IS NOT NULL)
        ) AS mid
    """
    try:
        med = _scalar(median_sql, conn=conn)
        result["median_premium"] = float(med) if med is not None else None
    except Exception:  # noqa: BLE001
        result["median_premium"] = None

    return result


def rejection_reason_distribution(conn=None) -> list[dict]:
    """
    Count of rejected records grouped by rejection_reason.

    Returns
    -------
    list of dicts with keys:
        rejection_reason  str
        record_count      int
        pct_of_rejected   float
    """
    sql = """
        SELECT
            COALESCE(rejection_reason, 'Unknown') AS rejection_reason,
            COUNT(*)                               AS record_count,
            ROUND(COUNT(*) * 100.0 /
                  NULLIF(SUM(COUNT(*)) OVER (), 0), 2) AS pct_of_rejected
        FROM gold_rejected_records
        GROUP BY rejection_reason
        ORDER BY record_count DESC
    """
    return _query(sql, conn=conn)


def data_quality_pass_rate(conn=None) -> dict:
    """
    Overall data quality pass rate: valid records as a share of total input.

    Returns
    -------
    dict with keys:
        total_input      int
        total_valid      int
        total_rejected   int
        pass_rate_pct    float
        reject_rate_pct  float
    """
    valid_sql   = "SELECT COUNT(*) AS n FROM gold_valid_policies"
    rejected_sql = "SELECT COUNT(*) AS n FROM gold_rejected_records"

    valid_rows    = _query(valid_sql, conn=conn)
    rejected_rows = _query(rejected_sql, conn=conn)

    n_valid    = int(valid_rows[0]["n"]) if valid_rows else 0
    n_rejected = int(rejected_rows[0]["n"]) if rejected_rows else 0
    n_total    = n_valid + n_rejected

    return {
        "total_input":    n_total,
        "total_valid":    n_valid,
        "total_rejected": n_rejected,
        "pass_rate_pct":  round(n_valid / n_total * 100, 3) if n_total else 0.0,
        "reject_rate_pct": round(n_rejected / n_total * 100, 3) if n_total else 0.0,
    }


def batch_processing_log(limit: int = 50, conn=None) -> list[dict]:
    """
    Recent batch processing log entries, most recent first.

    Parameters
    ----------
    limit : int
        Maximum rows to return (default 50).

    Returns
    -------
    list of dicts with all gold_batch_log columns.
    """
    sql = """
        SELECT
            batch_id, source_region, source_file,
            ingested_at_utc, processed_at_utc, loaded_at_utc,
            input_record_count, valid_record_count,
            invalid_record_count, duplicate_record_count,
            final_silver_record_count, total_rejected_record_count,
            pass_rate_pct,
            s3_enabled, s3_success, s3_bucket
        FROM gold_batch_log
        ORDER BY loaded_at_utc DESC
        LIMIT %s
    """
    return _query(sql, (limit,), conn=conn)


def policy_type_premium_breakdown(conn=None) -> list[dict]:
    """
    Premium statistics broken down by policy_type × source_region.

    Useful for the Streamlit heatmap / cross-tab widget.

    Returns
    -------
    list of dicts with keys:
        policy_type, source_region,
        policy_count, total_premium, avg_premium
    """
    sql = """
        SELECT
            COALESCE(policy_type, 'Unknown')      AS policy_type,
            COALESCE(source_region, 'Unknown')    AS source_region,
            COUNT(*)                              AS policy_count,
            ROUND(SUM(premium_amount), 2)         AS total_premium,
            ROUND(AVG(premium_amount), 2)         AS avg_premium
        FROM gold_valid_policies
        WHERE premium_amount IS NOT NULL
        GROUP BY policy_type, source_region
        ORDER BY policy_type, source_region
    """
    return _query(sql, conn=conn)


def regional_policy_summary(conn=None) -> list[dict]:
    """
    Per-region summary combining valid, rejected, and quality metrics.

    Returns
    -------
    list of dicts with keys:
        source_region, valid_count, rejected_count, total_input,
        pass_rate_pct, avg_premium, total_premium
    """
    sql = """
        SELECT
            r.source_region,
            COALESCE(v.valid_count, 0)              AS valid_count,
            COALESCE(rej.rejected_count, 0)         AS rejected_count,
            COALESCE(v.valid_count, 0)
              + COALESCE(rej.rejected_count, 0)      AS total_input,
            ROUND(
                COALESCE(v.valid_count, 0) * 100.0 /
                NULLIF(COALESCE(v.valid_count, 0)
                       + COALESCE(rej.rejected_count, 0), 0),
                2
            )                                        AS pass_rate_pct,
            ROUND(v.avg_premium, 2)                  AS avg_premium,
            ROUND(v.total_premium, 2)                AS total_premium
        FROM (
            SELECT source_region FROM gold_valid_policies
            UNION
            SELECT source_region FROM gold_rejected_records
        ) AS r
        LEFT JOIN (
            SELECT source_region,
                   COUNT(*) AS valid_count,
                   AVG(premium_amount) AS avg_premium,
                   SUM(premium_amount) AS total_premium
            FROM gold_valid_policies
            GROUP BY source_region
        ) AS v USING (source_region)
        LEFT JOIN (
            SELECT source_region, COUNT(*) AS rejected_count
            FROM gold_rejected_records
            GROUP BY source_region
        ) AS rej USING (source_region)
        ORDER BY total_input DESC
    """
    return _query(sql, conn=conn)


def top_policies_by_premium(n: int = 10, conn=None) -> list[dict]:
    """
    Top N valid policies by premium amount.

    Returns
    -------
    list of dicts with keys:
        policy_id, customer_name, policy_type, source_region,
        premium_amount, start_date
    """
    sql = """
        SELECT
            policy_id, customer_name, policy_type,
            source_region, premium_amount, start_date
        FROM gold_valid_policies
        WHERE premium_amount IS NOT NULL
        ORDER BY premium_amount DESC
        LIMIT %s
    """
    return _query(sql, (n,), conn=conn)


def monthly_policy_starts(conn=None) -> list[dict]:
    """
    Count of policies started per calendar month.

    Returns
    -------
    list of dicts with keys: year_month (str "YYYY-MM"), policy_count (int)
    """
    sql = """
        SELECT
            DATE_FORMAT(start_date, '%%Y-%%m') AS year_month,
            COUNT(*)                           AS policy_count
        FROM gold_valid_policies
        WHERE start_date IS NOT NULL
        GROUP BY year_month
        ORDER BY year_month
    """
    return _query(sql, conn=conn)
