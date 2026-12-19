"""
silver/quarantine.py
─────────────────────
Quarantine management for invalid Silver records.

Design rules
────────────
* Invalid records are separated, never deleted or 'repaired'.
* The original record content is preserved (normalized values plus the
  raw_* traceability columns created during normalization).
* Every applicable rejection reason is retained: the validator emits
  '|'-separated reason codes and messages, and this module expands them
  into a machine-readable rejection report.
* Each quarantined record carries a stable quarantine identifier and a
  processing timestamp, plus source region / source file / batch_id /
  csv_line lineage from the Bronze layer.

Public API
──────────
build_quarantine(invalid_df, processed_at=None) -> pd.DataFrame
build_rejection_report(quarantine_df) -> list[dict]
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from .validator import (
    REASON_CODES_COL,
    REASON_MESSAGES_COL,
    REASON_SEP,
)

QUARANTINE_ID_COL = "quarantine_id"
QUARANTINED_AT_COL = "quarantined_at_utc"


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def build_quarantine(
    invalid_df: pd.DataFrame,
    processed_at: Optional[datetime] = None,
) -> pd.DataFrame:
    """
    Build the quarantine DataFrame from validator-rejected records.

    Parameters
    ----------
    invalid_df : pd.DataFrame
        Output of silver.validator.validate_dataframe (invalid branch).
        Columns rejection_reason_codes / rejection_reason_messages are
        expected; missing ones are added empty so downstream consumers
        always see a stable schema.
    processed_at : datetime, optional
        Timestamp recorded on every quarantined record (defaults to now,
        UTC; tests can inject a fixed value).

    Returns
    -------
    pd.DataFrame
        Copy of invalid_df with quarantine_id and quarantined_at_utc
        columns added. Empty input yields an empty quarantine frame with
        the same columns.
    """
    if processed_at is None:
        processed_at = datetime.now(timezone.utc)

    quarantine = invalid_df.copy()
    for col in (REASON_CODES_COL, REASON_MESSAGES_COL):
        if col not in quarantine.columns:
            quarantine[col] = pd.Series(index=quarantine.index, dtype=object)

    timestamps = processed_at.astimezone(timezone.utc).isoformat()

    if quarantine.empty:
        quarantine[QUARANTINE_ID_COL] = pd.Series(
            index=quarantine.index, dtype=object
        )
        quarantine[QUARANTINED_AT_COL] = pd.Series(
            index=quarantine.index, dtype=object
        )
        return quarantine

    ids: list[str] = []
    for record in quarantine.to_dict("records"):
        batch = record.get("batch_id", "") or ""
        line = record.get("csv_line", "") or ""
        if batch or line:
            ids.append(f"q_{batch}_{line}" if batch and line
                       else f"q_{batch or line}")
        else:
            policy = record.get("policy_id", "")
            ids.append(f"q_policy_{policy}" if policy else "q_unidentified")
    quarantine[QUARANTINE_ID_COL] = ids
    quarantine[QUARANTINED_AT_COL] = timestamps
    return quarantine


def build_rejection_report(quarantine_df: pd.DataFrame) -> list[dict]:
    """
    Build a machine-readable rejection report from a quarantine DataFrame.

    Returns one entry per quarantined record:
      quarantine_id, batch_id, csv_line, policy_id, source_file,
      source_region, reason_codes (list), reason_messages (list).
    """
    report: list[dict] = []
    if quarantine_df is None or quarantine_df.empty:
        return report

    for record in quarantine_df.to_dict("records"):
        codes_raw = record.get(REASON_CODES_COL) or ""
        messages_raw = record.get(REASON_MESSAGES_COL) or ""
        codes = [c for c in str(codes_raw).split(REASON_SEP) if c]
        messages = [m for m in str(messages_raw).split(REASON_SEP) if m]
        report.append({
            "quarantine_id": record.get(QUARANTINE_ID_COL, ""),
            "batch_id":      record.get("batch_id", ""),
            "csv_line":      record.get("csv_line", ""),
            "policy_id":     record.get("policy_id", ""),
            "source_file":   record.get("source_file", ""),
            "source_region": record.get("source_region", ""),
            "reason_codes":  codes,
            "reason_messages": messages,
        })
    return report
