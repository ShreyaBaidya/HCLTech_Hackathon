"""
gold.quarantine_export – Rejected-record export and rejection summary for the
Gold layer.

This module reads directly from the ``gold_rejected_records`` table that is
already populated by ``gold.loader.load_silver_to_gold``, which writes every
record from Silver's ``rejected_data`` output – validation failures annotated
by ``silver.quarantine.build_quarantine`` plus removed exact duplicates
annotated by ``silver.deduplicator.deduplicate_dataframe``.

Nothing here re-runs the Silver pipeline or re-builds quarantine data from
scratch.  It exposes two read-only functions:

``get_rejected_records_csv(conn=None, batch_id=None) -> str``
    Serialise the full rejected-records table (or one batch) to a CSV string
    that Streamlit can serve directly with ``st.download_button``.

``get_rejection_summary(conn=None) -> dict``
    Assemble a Streamlit-ready rejection summary with:
    - reason distribution (count + %)
    - per-region rejection breakdown
    - raw-value coverage (what fraction of rows have raw_premium_amount /
      raw_start_date populated)
    - per-batch rejection counts
    - top-level totals compatible with the accounting identity
      total_input == total_valid + total_rejected

Both accept an optional ``conn`` for connection reuse.  When ``conn`` is
None a fresh connection is opened and closed inside the call.
"""

from __future__ import annotations

import csv
import io
import logging
from decimal import Decimal
from typing import Optional

from gold.connection import get_connection

logger = logging.getLogger(__name__)

# Columns written to the downloadable CSV, in display order.
# Source lineage comes first so the recipient can always trace back to the
# original CSV row; rejection audit columns follow; business columns last.
_CSV_COLUMNS = [
    # Lineage (always populated)
    "source_region",
    "source_file",
    "csv_line",
    "batch_id",
    # Rejection reason (always populated for every row in the table)
    "rejection_reason",
    "rejection_reason_codes",
    "rejection_reason_messages",
    # Business columns (may be NULL when the rejection reason is "missing")
    "policy_id",
    "customer_name",
    "policy_type",
    "premium_amount",
    "start_date",
    "customer_id",
    "city",
    # Raw traceability (NULL for duplicate rejections; present for quarantined rows)
    "raw_premium_amount",
    "raw_start_date",
    # Quarantine audit (NULL for duplicate rejections)
    "quarantine_id",
    "quarantined_at_utc",
    # Duplicate audit (NULL for validation failures)
    "duplicate_type",
    "record_disposition",
    "retained_policy_id",
    "retained_csv_line",
    "retained_batch_id",
    # Gold load timestamp
    "loaded_at_utc",
]

_SELECT_ALL = (
    "SELECT " + ", ".join(_CSV_COLUMNS) + " FROM gold_rejected_records"
)
_SELECT_BY_BATCH = _SELECT_ALL + " WHERE batch_id = %s"
_ORDER = " ORDER BY source_region, source_file, CAST(csv_line AS UNSIGNED), batch_id"


def _q(conn, sql: str, params: tuple = ()) -> list[dict]:
    """Execute *sql* with *params*, return all rows as list[dict]."""
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return list(cur.fetchall())


def _to_str(v) -> str:
    """Render any value (including Decimal / None) to a plain string."""
    if v is None:
        return ""
    if isinstance(v, Decimal):
        return str(float(v))
    return str(v)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_rejected_records_csv(
    conn=None,
    batch_id: Optional[str] = None,
) -> str:
    """
    Return the contents of ``gold_rejected_records`` as a UTF-8 CSV string.

    Parameters
    ----------
    conn : PyMySQL connection, optional
        When None a fresh read-only connection is opened and closed.
    batch_id : str, optional
        When supplied, only rows for that batch are exported.

    Returns
    -------
    str
        A CSV string with a header row followed by one data row per rejected
        record.  Every row preserves:
        - Source lineage: source_region, source_file, csv_line, batch_id
        - Rejection reason (human label + machine codes + messages)
        - Business columns as written to Gold (may be empty for the field
          that caused the rejection)
        - raw_premium_amount / raw_start_date traceability strings
        - Quarantine audit columns (quarantine_id, quarantined_at_utc)
        - Duplicate audit columns (duplicate_type, retained_policy_id, …)

    Usage in Streamlit
    ------------------
        from gold.quarantine_export import get_rejected_records_csv
        csv_data = get_rejected_records_csv()
        st.download_button(
            label="⬇ Download rejected records (CSV)",
            data=csv_data,
            file_name="rejected_records.csv",
            mime="text/csv",
        )
    """
    _owned = conn is None
    if _owned:
        conn = get_connection(autocommit=True)
    try:
        if batch_id:
            sql = _SELECT_BY_BATCH + _ORDER
            rows = _q(conn, sql, (batch_id,))
        else:
            sql = _SELECT_ALL + _ORDER
            rows = _q(conn, sql)

        buf = io.StringIO()
        writer = csv.DictWriter(
            buf,
            fieldnames=_CSV_COLUMNS,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _to_str(row.get(k)) for k in _CSV_COLUMNS})

        csv_text = buf.getvalue()
        logger.debug(
            "get_rejected_records_csv: exported %d rows (batch_id=%s)",
            len(rows), batch_id or "all",
        )
        return csv_text
    finally:
        if _owned:
            conn.close()


def get_rejection_summary(conn=None) -> dict:
    """
    Assemble a Streamlit-ready rejection summary from ``gold_rejected_records``.

    Reuses the existing ``gold_rejected_records`` table populated by
    ``gold.loader.load_silver_to_gold``; never re-runs the Silver pipeline.

    Returns
    -------
    dict with keys:

    total_rejected : int
        Total rows in gold_rejected_records.

    reason_distribution : list[dict]
        One entry per distinct rejection_reason:
        { rejection_reason, record_count, pct_of_rejected }
        Sorted descending by record_count.

    region_breakdown : list[dict]
        One entry per source_region:
        { source_region, rejected_count, pct_of_rejected }

    file_breakdown : list[dict]
        One entry per (source_region, source_file) pair:
        { source_region, source_file, rejected_count }

    validation_vs_duplicate : dict
        { validation_failures: int, duplicate_rejections: int }
        Validation failures = rows whose rejection_reason_codes do NOT
        start with 'DUPLICATE_POLICY_ID'.
        Duplicate rejections = rows whose rejection_reason is exactly
        'Duplicate policy ID'.

    raw_value_coverage : dict
        { rows_with_raw_premium: int, rows_with_raw_start_date: int,
          total_rows: int }
        Shows what fraction of rejected rows carry raw traceability strings
        (all quarantined rows do; duplicate-rejected rows typically do not).

    per_batch : list[dict]
        { batch_id, source_file, source_region, rejected_count }
        One entry per (batch_id, source_file) combination.

    Usage in Streamlit
    ------------------
        from gold.quarantine_export import get_rejection_summary
        s = get_rejection_summary()
        st.metric("Total rejected", s["total_rejected"])
        st.dataframe(pd.DataFrame(s["reason_distribution"]))
        st.dataframe(pd.DataFrame(s["region_breakdown"]))
    """
    _owned = conn is None
    if _owned:
        conn = get_connection(autocommit=True)
    try:
        total_rows = _q(conn,
            "SELECT COUNT(*) AS n FROM gold_rejected_records")
        total_rejected = int(total_rows[0]["n"]) if total_rows else 0

        # ── Reason distribution ───────────────────────────────────────────
        reason_rows = _q(conn, """
            SELECT
                COALESCE(rejection_reason, 'Unknown') AS rejection_reason,
                COUNT(*)                              AS record_count
            FROM gold_rejected_records
            GROUP BY rejection_reason
            ORDER BY record_count DESC
        """)
        reason_dist = []
        for r in reason_rows:
            cnt = int(r["record_count"])
            reason_dist.append({
                "rejection_reason": r["rejection_reason"],
                "record_count":     cnt,
                "pct_of_rejected":  round(cnt / total_rejected * 100, 2)
                                    if total_rejected else 0.0,
            })

        # ── Region breakdown ──────────────────────────────────────────────
        region_rows = _q(conn, """
            SELECT
                COALESCE(source_region, 'Unknown') AS source_region,
                COUNT(*) AS rejected_count
            FROM gold_rejected_records
            GROUP BY source_region
            ORDER BY rejected_count DESC
        """)
        region_breakdown = []
        for r in region_rows:
            cnt = int(r["rejected_count"])
            region_breakdown.append({
                "source_region":   r["source_region"],
                "rejected_count":  cnt,
                "pct_of_rejected": round(cnt / total_rejected * 100, 2)
                                   if total_rejected else 0.0,
            })

        # ── File breakdown ────────────────────────────────────────────────
        file_rows = _q(conn, """
            SELECT
                COALESCE(source_region, 'Unknown') AS source_region,
                COALESCE(source_file,   'Unknown') AS source_file,
                COUNT(*) AS rejected_count
            FROM gold_rejected_records
            GROUP BY source_region, source_file
            ORDER BY source_region, rejected_count DESC
        """)
        file_breakdown = [
            {
                "source_region":  r["source_region"],
                "source_file":    r["source_file"],
                "rejected_count": int(r["rejected_count"]),
            }
            for r in file_rows
        ]

        # ── Validation failures vs duplicate rejections ───────────────────
        # Duplicate-rejected rows carry rejection_reason = 'Duplicate policy ID'
        # exactly (set by silver.deduplicator via deduplication.json).
        dup_rows = _q(conn, """
            SELECT COUNT(*) AS n
            FROM gold_rejected_records
            WHERE rejection_reason = 'Duplicate policy ID'
        """)
        dup_count  = int(dup_rows[0]["n"]) if dup_rows else 0
        val_count  = total_rejected - dup_count

        # ── Raw-value coverage ────────────────────────────────────────────
        # raw_premium_amount and raw_start_date are populated by
        # silver.normalizer for every quarantined validation failure.
        # Duplicate-rejected rows do NOT have them (the deduplicator does not
        # re-add the normalizer's traceability columns).
        raw_prem_rows = _q(conn, """
            SELECT COUNT(*) AS n
            FROM gold_rejected_records
            WHERE raw_premium_amount IS NOT NULL
              AND raw_premium_amount <> ''
        """)
        raw_date_rows = _q(conn, """
            SELECT COUNT(*) AS n
            FROM gold_rejected_records
            WHERE raw_start_date IS NOT NULL
              AND raw_start_date <> ''
        """)

        # ── Per-batch counts ──────────────────────────────────────────────
        batch_rows = _q(conn, """
            SELECT
                COALESCE(batch_id,      'Unknown') AS batch_id,
                COALESCE(source_file,   'Unknown') AS source_file,
                COALESCE(source_region, 'Unknown') AS source_region,
                COUNT(*) AS rejected_count
            FROM gold_rejected_records
            GROUP BY batch_id, source_file, source_region
            ORDER BY rejected_count DESC
        """)
        per_batch = [
            {
                "batch_id":       r["batch_id"],
                "source_file":    r["source_file"],
                "source_region":  r["source_region"],
                "rejected_count": int(r["rejected_count"]),
            }
            for r in batch_rows
        ]

        return {
            "total_rejected":          total_rejected,
            "reason_distribution":     reason_dist,
            "region_breakdown":        region_breakdown,
            "file_breakdown":          file_breakdown,
            "validation_vs_duplicate": {
                "validation_failures":  val_count,
                "duplicate_rejections": dup_count,
            },
            "raw_value_coverage": {
                "rows_with_raw_premium":    int(raw_prem_rows[0]["n"])
                                            if raw_prem_rows else 0,
                "rows_with_raw_start_date": int(raw_date_rows[0]["n"])
                                            if raw_date_rows else 0,
                "total_rows":               total_rejected,
            },
            "per_batch": per_batch,
        }
    finally:
        if _owned:
            conn.close()
