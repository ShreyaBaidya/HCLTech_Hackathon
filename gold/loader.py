"""
gold.loader – Load Silver pipeline output into the Gold MySQL layer.

Entry point: load_silver_to_gold(silver_result, conn=None) -> dict

The function accepts the dict returned by silver.pipeline.run_silver_pipeline()
and writes three tables:
  * gold_valid_policies   ← silver_result["silver_data"]
  * gold_rejected_records ← silver_result["rejected_data"]
  * gold_batch_log        ← one row per batch from silver_result["silver_metadata"]

Design
------
* Every INSERT uses ON DUPLICATE KEY UPDATE with a no-op sentinel so that
  re-loading the same batch is idempotent rather than an error.
* All values are passed as parameterized placeholders – no string
  interpolation.
* Rows are inserted in chunks inside a single transaction; if anything fails
  the transaction is rolled back and the error is re-raised.
* NaN / NaT / None values from pandas are converted to Python None so
  PyMySQL maps them to SQL NULL.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timezone
from typing import Any, Optional

import pandas as pd

from gold.connection import get_connection
from gold.schema import create_tables

logger = logging.getLogger(__name__)

_CHUNK_SIZE = 500  # rows per INSERT batch


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_silver_to_gold(
    silver_result: dict,
    conn=None,
    create_if_missing: bool = True,
) -> dict:
    """
    Persist a Silver pipeline result into the Gold MySQL layer.

    Parameters
    ----------
    silver_result : dict
        Return value of ``silver.pipeline.run_silver_pipeline()``.
        Required keys: ``silver_data``, ``rejected_data``, ``silver_metadata``.
    conn : PyMySQL connection, optional
        When None a new connection is opened and closed inside this call.
    create_if_missing : bool
        When True (default), call ``create_tables()`` before loading so the
        tables are created on first run without a separate setup step.

    Returns
    -------
    dict with keys:
        valid_inserted      int   – rows inserted into gold_valid_policies
        valid_skipped       int   – duplicate rows skipped (batch already loaded)
        rejected_inserted   int   – rows inserted into gold_rejected_records
        rejected_skipped    int   – duplicate rows skipped
        batch_logs_inserted int   – rows inserted into gold_batch_log
        errors              list  – any non-fatal per-row errors collected
    """
    _owned = conn is None
    if _owned:
        conn = get_connection(autocommit=False)

    try:
        if create_if_missing:
            create_tables(conn)

        silver_df: pd.DataFrame = silver_result.get("silver_data", pd.DataFrame())
        rejected_df: pd.DataFrame = silver_result.get("rejected_data", pd.DataFrame())
        metadata: dict = silver_result.get("silver_metadata", {})

        result = {
            "valid_inserted": 0,
            "valid_skipped": 0,
            "rejected_inserted": 0,
            "rejected_skipped": 0,
            "batch_logs_inserted": 0,
            "errors": [],
        }

        vi, vs = _load_valid_policies(conn, silver_df)
        result["valid_inserted"] = vi
        result["valid_skipped"] = vs

        ri, rs = _load_rejected_records(conn, rejected_df)
        result["rejected_inserted"] = ri
        result["rejected_skipped"] = rs

        bi = _load_batch_log(conn, metadata)
        result["batch_logs_inserted"] = bi

        conn.commit()
        logger.info(
            "Gold load complete | valid=%d (skip=%d) | rejected=%d (skip=%d)"
            " | batch_logs=%d",
            vi, vs, ri, rs, bi,
        )
        return result

    except Exception:
        conn.rollback()
        logger.exception("Gold load failed; transaction rolled back.")
        raise
    finally:
        if _owned:
            conn.close()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _py(value: Any) -> Any:
    """
    Convert a pandas NA / NaN / NaT to Python None for PyMySQL.
    Leave all other values intact.
    """
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _safe_date(value: Any) -> Optional[str]:
    """
    Return an ISO date string "YYYY-MM-DD" or None.
    MySQL DATE columns accept strings in that format via PyMySQL.
    """
    v = _py(value)
    if v is None:
        return None
    s = str(v).strip()
    # Already ISO "YYYY-MM-DD"?
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        return s
    # Fallback: try parsing with pandas
    try:
        ts = pd.to_datetime(s, dayfirst=False)
        return ts.strftime("%Y-%m-%d")
    except Exception:  # noqa: BLE001
        return None


def _safe_decimal(value: Any) -> Optional[float]:
    """Return a float suitable for MySQL DECIMAL(12,2) or None."""
    v = _py(value)
    if v is None:
        return None
    try:
        return round(float(v), 2)
    except (TypeError, ValueError):
        return None


def _chunked(lst: list, size: int):
    """Yield successive chunks of *size* from *lst*."""
    for i in range(0, len(lst), size):
        yield lst[i : i + size]


# ---------------------------------------------------------------------------
# Valid policies loader
# ---------------------------------------------------------------------------

_INSERT_VALID = """
INSERT INTO gold_valid_policies
    (policy_id, customer_id, customer_name, policy_type,
     premium_amount, start_date, city,
     source_file, source_region, csv_line, batch_id)
VALUES
    (%s, %s, %s, %s,  %s, %s, %s,  %s, %s, %s, %s)
ON DUPLICATE KEY UPDATE
    loaded_at_utc = loaded_at_utc
"""
# ON DUPLICATE KEY … loaded_at_utc = loaded_at_utc is a no-op that lets
# executemany() report affected_rows=0 for skipped rows without an error.
# The UNIQUE constraint is on (source_file, csv_line, batch_id) so that:
#   * Re-loading the same batch is idempotent (same lineage triple → skip).
#   * Two rows sharing a policy_id but from different source positions are
#     both stored, preserving Silver's conflicting-duplicate retention.


def _load_valid_policies(conn, df: pd.DataFrame) -> tuple[int, int]:
    if df is None or df.empty:
        return 0, 0

    rows = []
    for _, row in df.iterrows():
        rows.append((
            _py(row.get("policy_id")),
            _py(row.get("customer_id")),
            _py(row.get("customer_name")),
            _py(row.get("policy_type")),
            _safe_decimal(row.get("premium_amount")),
            _safe_date(row.get("start_date")),
            _py(row.get("city")),
            _py(row.get("source_file")),
            _py(row.get("source_region")),
            str(_py(row.get("csv_line")) or ""),
            _py(row.get("batch_id")),
        ))

    inserted = skipped = 0
    with conn.cursor() as cur:
        for chunk in _chunked(rows, _CHUNK_SIZE):
            cur.executemany(_INSERT_VALID, chunk)
            # affected_rows == 1 → inserted, 0 → skipped (dup key no-op)
            affected = cur.rowcount
            # executemany rowcount: sum of per-row affected counts
            # INSERT: 1 per new row; ON DUPLICATE no-op: 0 per skipped row
            inserted += min(affected, len(chunk))
            skipped += max(0, len(chunk) - affected)

    logger.debug("Valid policies: inserted=%d skipped=%d", inserted, skipped)
    return inserted, skipped


# ---------------------------------------------------------------------------
# Rejected records loader
# ---------------------------------------------------------------------------

_INSERT_REJECTED = """
INSERT INTO gold_rejected_records
    (policy_id, customer_id, customer_name, policy_type,
     premium_amount, start_date, city,
     source_file, source_region, csv_line, batch_id,
     rejection_reason, rejection_reason_codes, rejection_reason_messages,
     raw_premium_amount, raw_start_date,
     quarantine_id, quarantined_at_utc,
     duplicate_type, record_disposition,
     retained_policy_id, retained_csv_line, retained_batch_id)
VALUES
    (%s, %s, %s, %s,  %s, %s, %s,  %s, %s, %s, %s,
     %s, %s, %s,  %s, %s,  %s, %s,  %s, %s,  %s, %s, %s)
ON DUPLICATE KEY UPDATE
    loaded_at_utc = loaded_at_utc
"""


def _load_rejected_records(conn, df: pd.DataFrame) -> tuple[int, int]:
    if df is None or df.empty:
        return 0, 0

    rows = []
    for _, row in df.iterrows():
        rows.append((
            _py(row.get("policy_id")),
            _py(row.get("customer_id")),
            _py(row.get("customer_name")),
            _py(row.get("policy_type")),
            _safe_decimal(row.get("premium_amount")),
            _safe_date(row.get("start_date")),
            _py(row.get("city")),
            _py(row.get("source_file")),
            _py(row.get("source_region")),
            str(_py(row.get("csv_line")) or ""),
            _py(row.get("batch_id")),
            _py(row.get("rejection_reason")),
            _py(row.get("rejection_reason_codes")),
            _py(row.get("rejection_reason_messages")),
            _py(row.get("raw_premium_amount")),
            _py(row.get("raw_start_date")),
            _py(row.get("quarantine_id")),
            _py(row.get("quarantined_at_utc")),
            _py(row.get("duplicate_type")),
            _py(row.get("record_disposition")),
            _py(row.get("retained_policy_id")),
            str(_py(row.get("retained_csv_line")) or "") or None,
            _py(row.get("retained_batch_id")),
        ))

    inserted = skipped = 0
    with conn.cursor() as cur:
        for chunk in _chunked(rows, _CHUNK_SIZE):
            cur.executemany(_INSERT_REJECTED, chunk)
            affected = cur.rowcount
            inserted += min(affected, len(chunk))
            skipped += max(0, len(chunk) - affected)

    logger.debug("Rejected records: inserted=%d skipped=%d", inserted, skipped)
    return inserted, skipped


# ---------------------------------------------------------------------------
# Batch log loader
# ---------------------------------------------------------------------------

_INSERT_BATCH_LOG = """
INSERT INTO gold_batch_log
    (batch_id, source_region, source_file,
     ingested_at_utc, processed_at_utc,
     input_record_count, normalized_record_count, valid_record_count,
     invalid_record_count, duplicate_record_count, final_silver_record_count,
     total_rejected_record_count, pass_rate_pct,
     file_hash_sha256,
     s3_enabled, s3_success, s3_bucket, s3_prefix, s3_endpoint_url)
VALUES
    (%s, %s, %s,  %s, %s,  %s, %s, %s,  %s, %s, %s,  %s, %s,  %s,
     %s, %s, %s, %s, %s)
ON DUPLICATE KEY UPDATE
    loaded_at_utc = loaded_at_utc
"""


def _pass_rate(meta: dict) -> Optional[float]:
    total = meta.get("total_input_record_count") or meta.get("input_record_count") or 0
    final = meta.get("final_silver_record_count") or 0
    if not total:
        return None
    return round(final / total * 100, 3)


def _load_batch_log(conn, metadata: dict) -> int:
    """
    Insert one row per batch listed in silver_metadata['batches'].

    Each batch row must carry its own record counts, not the pipeline-wide
    totals.  silver_metadata contains per-batch counts in two places:
      * batch["row_count"]  – the input record count for that file (from Bronze)
      * metadata["region_counts"][region] – {input_record_count,
            final_valid_record_count, rejected_record_count} for that region

    The pipeline-wide aggregate columns (normalized, invalid, duplicate) are
    not broken down per batch by Silver, so they are stored as NULL per batch
    row rather than repeating the global total N times (which would cause
    SUM(input_record_count) to be N × true_total in reconciliation queries).
    """
    batches: list[dict] = metadata.get("batches", [])
    if not batches:
        return 0

    processed_at = metadata.get("processed_at_utc", "")
    region_counts: dict = metadata.get("region_counts", {})

    rows = []
    for batch in batches:
        region = batch.get("source_region", "")
        rc = region_counts.get(region, {})

        # Per-batch input count comes from Bronze (batch["row_count"]).
        batch_input = int(batch.get("row_count", 0))

        # Per-batch valid and rejected come from Silver's region_counts.
        batch_valid    = rc.get("final_valid_record_count")
        batch_rejected = rc.get("rejected_record_count")

        # Pass rate: computed only when both numbers are available.
        if batch_input and batch_valid is not None:
            batch_pass_rate = round(batch_valid / batch_input * 100, 3)
        else:
            batch_pass_rate = None

        rows.append((
            batch.get("batch_id", ""),
            region,
            batch.get("source_file", ""),
            batch.get("ingested_at_utc", ""),
            processed_at,
            batch_input,            # input_record_count  – per-batch
            None,                   # normalized_record_count – not available per batch
            None,                   # valid_record_count      – stored in final_silver (below)
            None,                   # invalid_record_count    – not available per batch
            None,                   # duplicate_record_count  – not available per batch
            batch_valid,            # final_silver_record_count – per-batch from region_counts
            batch_rejected,         # total_rejected_record_count – per-batch
            batch_pass_rate,
            batch.get("file_hash_sha256", ""),
            int(batch["s3_enabled"]) if batch.get("s3_enabled") is not None else None,
            int(batch["s3_success"]) if batch.get("s3_success") is not None else None,
            "",  # s3_bucket – not stored per-batch in metadata
            "",  # s3_prefix placeholder
            "",  # s3_endpoint_url placeholder
        ))

    inserted = 0
    with conn.cursor() as cur:
        for chunk in _chunked(rows, _CHUNK_SIZE):
            cur.executemany(_INSERT_BATCH_LOG, chunk)
            inserted += min(cur.rowcount, len(chunk))

    logger.debug("Batch log: inserted=%d", inserted)
    return inserted
